# loess_driver.jl: local regression with Loess.jl for --infer
using Loess
xs = collect(range(0.0, 10.0; length = 50))
ys = sin.(xs) .+ 0.1 .* cos.(3 .* xs)
model = loess(xs, ys, span = 0.5)
println(predict(model, [1.0, 2.5, 7.0]))
model2 = loess(xs, ys, span = 0.3, degree = 1)
println(predict(model2, 5.0))
