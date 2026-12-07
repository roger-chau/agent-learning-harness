Mock CUDA headers for `tests/test_lab_sources.py`: just enough declarations for `g++ -fsyntax-only` to
type-check the labs' CUDA sources on a machine without a GPU or the CUDA toolkit. They catch typos,
undeclared names and mismatched arguments in lab code; they don't check real CUDA API signatures beyond
what is declared here, and nothing compiled against them can run.
