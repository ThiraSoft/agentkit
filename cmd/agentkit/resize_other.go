//go:build !unix

package main

// onResize does nothing where the terminal does not tell its new size.
func onResize(func()) (stop func()) { return func() {} }
