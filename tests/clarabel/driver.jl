# driver.jl: exercise the nonnegative and second-order cone operations on
# fixed data and print every result, so the Julia and the translated Fortran
# outputs can be compared number by number.

function exercise(K, s, z, dz, ds, settings)
    n = length(s)
    ok = update_scaling!(K, s, z, 1.0, PrimalDual)
    x = [0.3 * i - 0.5 for i in 1:n]
    W = zeros(n)
    Winv = zeros(n)
    Hs = zeros(n)
    mul_W!(K, :N, W, x)
    mul_Winv!(K, :T, Winv, x)
    mul_Hs!(K, Hs, x, zeros(n))
    ads = zeros(n)
    affine_ds!(K, ads, s)
    αz, αs = step_length(K, dz, ds, z, s, settings, 1.0)
    bar = compute_barrier(K, z, s, dz, ds, 0.5 * min(αz, αs))
    α, β = margins(K, z, PrimalCone)
    shift = zeros(n)
    combined_ds_shift!(K, shift, copy(dz), copy(ds), 0.1)
    out = zeros(n)
    Δs_from_Δz_offset!(K, out, ads, zeros(n), z)
    circ = zeros(n)
    circ_op!(K, circ, s, z)
    inv_circ = zeros(n)
    inv_circ_op!(K, inv_circ, s, z)
    shifted = copy(z)
    scaled_unit_shift!(K, shifted, 0.25, PrimalCone)
    println("ok ", ok)
    println("W ", W)
    println("Winv ", Winv)
    println("Hs ", Hs)
    println("affine_ds ", ads)
    println("step ", αz, " ", αs)
    println("barrier ", bar)
    println("margins ", α, " ", β)
    println("shift ", shift)
    println("ds_offset ", out)
    println("circ ", circ, " ", inv_circ)
    println("unit_shift ", shifted)
end

settings = Settings{Float64}()

# nonnegative cone
K1 = NonnegativeCone{Float64}(4)
exercise(K1, [1.0, 2.0, 0.5, 3.0], [2.0, 0.5, 1.0, 0.25],
         [-0.5, 0.2, -0.1, 0.3], [0.4, -1.0, 0.2, -0.6], settings)
println("nn w ", K1.w, " lambda ", K1.λ)

# second-order cone of dimension 3 (dense scaling)
K2 = SecondOrderCone{Float64}(3)
exercise(K2, [3.0, 1.0, 0.5], [2.0, -0.5, 1.0],
         [-0.4, 0.3, 0.2], [0.2, -0.5, 0.6], settings)
println("soc3 w ", K2.w, " lambda ", K2.λ, " eta ", K2.η)

# second-order cone of dimension 6 (it also keeps sparse expansion data)
K3 = SecondOrderCone{Float64}(6)
exercise(K3, [4.0, 1.0, -0.5, 0.7, 0.2, 1.1], [3.0, -0.4, 0.9, 0.3, -1.0, 0.5],
         [-0.3, 0.2, 0.1, -0.2, 0.4, 0.05], [0.5, -0.2, 0.3, 0.1, -0.4, 0.2], settings)
println("soc6 w ", K3.w, " lambda ", K3.λ, " eta ", K3.η)
