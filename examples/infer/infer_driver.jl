# infer_driver.jl: calls the functions of infer_lib.jl so that Julia's type
# inference can be used to translate them (see infer_lib.jl). This file is
# kept out of examples/ (which run_tests.py runs): it has no output.
include("infer_lib.jl")
s, n = weighted_count([1.5, 2.0, 0.25], [true, false, true])
out = zeros(Int, 4)
cumulative!(out, [3, 1, 4, 1])
