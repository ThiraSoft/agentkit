package agentkit

// The check of a config file: every field that is missing, unknown or
// wrong is told at once, by name, rather than the first error a JSON
// decoder meets.

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
)

// providers are the values provider may take.
var providers = []string{"anthropic", "openai", "gemini", "mistral", "ollama", "llamacpp", "openai-compat"}

// needsModel are the providers whose requests must name a model.
var needsModel = []string{"anthropic", "openai", "gemini", "mistral", "ollama"}

// ConfigError lists what is wrong in a config file, one problem a line.
type ConfigError struct {
	Path     string
	Problems []string
}

func (e *ConfigError) Error() string {
	if len(e.Problems) == 1 {
		return fmt.Sprintf("agentkit: %s: %s", e.Path, e.Problems[0])
	}
	return fmt.Sprintf("agentkit: %s: %d problems:\n  %s", e.Path, len(e.Problems), strings.Join(e.Problems, "\n  "))
}

// decodeConfig reads raw, one JSON object, into f, field by field: an
// unknown field or a value of the wrong type is a problem of its own, and
// the reading goes on.
func decodeConfig(raw []byte, f *fileConfig) ([]string, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	var fields map[string]json.RawMessage
	if err := dec.Decode(&fields); err != nil {
		return nil, err
	}
	if dec.More() {
		return nil, errors.New("more than one JSON value")
	}
	if fields == nil {
		return nil, errors.New("the config is not an object")
	}
	v := reflect.ValueOf(f).Elem()
	byName := map[string]reflect.Value{}
	var names []string
	for i := 0; i < v.NumField(); i++ {
		name, _, _ := strings.Cut(v.Type().Field(i).Tag.Get("json"), ",")
		byName[name] = v.Field(i)
		names = append(names, name)
	}
	keys := make([]string, 0, len(fields))
	for k := range fields {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	var problems []string
	for _, k := range keys {
		field, ok := byName[k]
		if !ok {
			p := fmt.Sprintf("%s: unknown field", k)
			if near := nearest(k, names); near != "" {
				p += fmt.Sprintf(" (%s?)", near)
			}
			problems = append(problems, p)
			continue
		}
		fd := json.NewDecoder(bytes.NewReader(fields[k]))
		fd.DisallowUnknownFields()
		if err := fd.Decode(field.Addr().Interface()); err != nil {
			problems = append(problems, fmt.Sprintf("%s: %s", k, typeProblem(err)))
		}
	}
	return problems, nil
}

// typeProblem says in a few words what is wrong with a value.
func typeProblem(err error) string {
	var te *json.UnmarshalTypeError
	if errors.As(err, &te) {
		where := ""
		if te.Field != "" {
			where = " in " + te.Field
		}
		return fmt.Sprintf("expected %s%s, got %s", kindName(te.Type), where, te.Value)
	}
	return err.Error()
}

func kindName(t reflect.Type) string {
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	switch t.Kind() {
	case reflect.Bool:
		return "true or false"
	case reflect.Int, reflect.Int64:
		return "an integer"
	case reflect.Float64:
		return "a number"
	case reflect.String:
		return "a string"
	case reflect.Slice:
		if t.Elem().Kind() == reflect.Uint8 {
			return "a JSON value"
		}
		return "a list"
	case reflect.Map, reflect.Struct:
		return "an object"
	}
	return t.String()
}

// checkConfig lists what is missing or out of range in f.
func checkConfig(f *fileConfig) []string {
	var problems []string
	switch {
	case f.Provider == "":
		problems = append(problems, "provider: missing (one of "+strings.Join(providers, ", ")+")")
	case !slices.Contains(providers, f.Provider):
		problems = append(problems, fmt.Sprintf("provider: unknown %q (one of %s)", f.Provider, strings.Join(providers, ", ")))
	}
	if f.Model == "" && slices.Contains(needsModel, f.Provider) {
		problems = append(problems, "model: missing")
	}
	if f.BaseURL == "" && f.Provider == "openai-compat" {
		problems = append(problems, "baseURL: missing, openai-compat needs the server's address")
	}
	for _, t := range f.Tools {
		if !slices.Contains(Builtins(), t) {
			problems = append(problems, fmt.Sprintf("tools: no built-in tool %q (there are %s)", t, strings.Join(Builtins(), ", ")))
		}
	}
	for i, m := range f.MCP {
		at := fmt.Sprintf("mcp[%d]", i)
		if m.Name != "" {
			at = fmt.Sprintf("mcp %q", m.Name)
		} else {
			problems = append(problems, at+": name missing")
		}
		switch m.Transport {
		case "stdio":
			if m.Command == "" {
				problems = append(problems, at+": command missing")
			}
		case "sse", "streamable":
			if m.URL == "" {
				problems = append(problems, at+": url missing")
			}
		case "":
			problems = append(problems, at+": transport missing (stdio, sse or streamable)")
		default:
			problems = append(problems, fmt.Sprintf("%s: unknown transport %q (stdio, sse or streamable)", at, m.Transport))
		}
	}
	for i, a := range f.Agents {
		at := fmt.Sprintf("agents[%d]", i)
		if a.Name == "" {
			problems = append(problems, at+": name missing")
		} else {
			at = fmt.Sprintf("agents %q", a.Name)
		}
		if a.Config == "" {
			problems = append(problems, at+": config missing, the file of the sub-agent")
		}
	}
	for _, n := range []struct {
		name string
		v    int
	}{{"maxSteps", f.MaxSteps}, {"maxToolResult", f.MaxToolResult}, {"maxTokens", f.MaxTokens}, {"timeout", f.Timeout}} {
		if n.v < 0 {
			problems = append(problems, fmt.Sprintf("%s: %d is negative", n.name, n.v))
		}
	}
	if t := f.Temperature; t != nil && (*t < 0 || *t > 2) {
		problems = append(problems, fmt.Sprintf("temperature: %g is out of 0 to 2", *t))
	}
	return problems
}

// nearest is the name of names closest to s, if close enough to be a typo.
func nearest(s string, names []string) string {
	best, bestD := "", 3
	for _, n := range names {
		if d := distance(strings.ToLower(s), strings.ToLower(n)); d < bestD {
			best, bestD = n, d
		}
	}
	return best
}

// distance is the Levenshtein distance between a and b.
func distance(a, b string) int {
	ra, rb := []rune(a), []rune(b)
	prev := make([]int, len(rb)+1)
	for j := range prev {
		prev[j] = j
	}
	for i := 1; i <= len(ra); i++ {
		cur := make([]int, len(rb)+1)
		cur[0] = i
		for j := 1; j <= len(rb); j++ {
			cost := 1
			if ra[i-1] == rb[j-1] {
				cost = 0
			}
			cur[j] = min(prev[j]+1, cur[j-1]+1, prev[j-1]+cost)
		}
		prev = cur
	}
	return prev[len(rb)]
}
