# driver3d.jl: exercise the exponential and power cone operations on fixed
# data (points inside the cones) and print every result.

function exercise3d(K, s, z, dz, ds, settings)
    ok = update_scaling!(K, s, z, 0.7, PrimalDual)
    x = [0.4, -0.3, 0.2]
    Hs = zeros(3)
    mul_Hs!(K, Hs, x, zeros(3))
    Hblock = zeros(6)
    get_Hs!(K, Hblock)
    ads = zeros(3)
    affine_ds!(K, ads, s)
    shift = zeros(3)
    combined_ds_shift!(K, shift, copy(dz), copy(ds), 0.1)
    out = zeros(3)
    Δs_from_Δz_offset!(K, out, ads, zeros(3), z)
    αz, αs = step_length(K, dz, ds, z, s, settings, 1.0)
    bar = compute_barrier(K, z, s, dz, ds, 0.5 * min(αz, αs))
    u = zeros(3)
    v = zeros(3)
    unit_initialization!(K, u, v)
    println("ok ", ok)
    println("Hs ", Hs)
    println("Hblock ", Hblock)
    println("affine_ds ", ads)
    println("shift ", shift)
    println("ds_offset ", out)
    println("step ", αz, " ", αs)
    println("barrier ", bar)
    println("unit ", u, " ", v)
end

settings = Settings{Float64}()

# exponential cone: s inside the primal cone, z inside the dual cone
K4 = ExponentialCone{Float64}()
exercise3d(K4, [-1.0, 1.0, 2.0], [-1.0, 0.5, 2.0],
           [0.3, -0.2, 0.5], [-0.4, 0.1, 0.6], settings)
println("exp grad ", K4.grad, " z ", K4.z)

# power cone with alpha = 0.6
K5 = PowerCone{Float64}(0.6)
exercise3d(K5, [1.0, 2.0, 0.5], [1.0, 1.5, 0.4],
           [-0.2, 0.3, 0.1], [0.5, -0.3, 0.2], settings)
println("pow grad ", K5.grad, " z ", K5.z)
