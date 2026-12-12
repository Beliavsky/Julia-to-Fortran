# multifile.jl: a package split over several files (try --split DIR)
include("multifile_lib/vectors.jl")
include("multifile_lib/stats.jl")

x = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
println(mean(x), " ", stdev(x), " ", norm1(x))
println(zscores(x))
