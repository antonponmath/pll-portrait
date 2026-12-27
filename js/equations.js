// Shows the LaTeX in the text as equations: \( ... \) within a line, \[ ... \] separately

temml.renderMathInElement(document.body, {
  delimiters: [
    { left: "\\(", right: "\\)", display: false },
    { left: "\\[", right: "\\]", display: true },
  ],
});
