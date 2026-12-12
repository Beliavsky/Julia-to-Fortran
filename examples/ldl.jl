# ldl.jl: LDL' factorization of a quasi-definite sparse matrix in CSC form,
# following the algorithm of QDLDL (Stellato, Banjac, Goulart et al.).
# Only the upper triangle of A is stored: Ap (column pointers), Ai (row
# indices), Ax (values), all 1-based.

const QDLDL_UNKNOWN = 0

# elimination tree of A; returns the number of nonzeros in L
function etree!(n, Ap, Ai, work, Lnz, etree)
    for i in 1:n
        work[i] = 0
        Lnz[i] = 0
        etree[i] = QDLDL_UNKNOWN
    end
    for j in 1:n
        work[j] = j
        for p in Ap[j]:(Ap[j+1]-1)
            i = Ai[p]
            if i > j
                error("input matrix is not upper triangular")
            end
            while work[i] != j
                if etree[i] == QDLDL_UNKNOWN
                    etree[i] = j
                end
                Lnz[i] += 1
                work[i] = j
                i = etree[i]
            end
        end
    end
    return sum(Lnz)
end

# numeric factorization A = L*D*L' with unit lower triangular L
function factor!(n, Ap, Ai, Ax, Lp, Li, Lx, D, Dinv, Lnz, etree)
    yMarkers = fill(false, n)
    yVals = zeros(n)
    yIdx = zeros(Int, n)
    elimBuffer = zeros(Int, n)
    LNextSpaceInCol = zeros(Int, n)
    Lp[1] = 1
    for i in 1:n
        Lp[i+1] = Lp[i] + Lnz[i]
        LNextSpaceInCol[i] = Lp[i]
    end
    D[1] = Ax[1]
    D[1] == 0.0 && error("zero pivot")
    Dinv[1] = 1.0 / D[1]
    for k in 2:n
        nnzY = 0
        for i in Ap[k]:(Ap[k+1]-1)
            bidx = Ai[i]
            if bidx == k
                D[k] = Ax[i]
                continue
            end
            yVals[bidx] = Ax[i]
            nextIdx = bidx
            if !yMarkers[nextIdx]
                yMarkers[nextIdx] = true
                elimBuffer[1] = nextIdx
                nnzE = 1
                nextIdx = etree[bidx]
                while nextIdx != QDLDL_UNKNOWN && nextIdx < k
                    if yMarkers[nextIdx]
                        break
                    end
                    yMarkers[nextIdx] = true
                    nnzE += 1
                    elimBuffer[nnzE] = nextIdx
                    nextIdx = etree[nextIdx]
                end
                while nnzE > 0
                    nnzY += 1
                    yIdx[nnzY] = elimBuffer[nnzE]
                    nnzE -= 1
                end
            end
        end
        for i in nnzY:-1:1
            cidx = yIdx[i]
            tmpIdx = LNextSpaceInCol[cidx]
            yVals_cidx = yVals[cidx]
            for j in Lp[cidx]:(tmpIdx-1)
                yVals[Li[j]] -= Lx[j] * yVals_cidx
            end
            Li[tmpIdx] = k
            Lx[tmpIdx] = yVals_cidx * Dinv[cidx]
            D[k] -= yVals_cidx * Lx[tmpIdx]
            LNextSpaceInCol[cidx] += 1
            yVals[cidx] = 0.0
            yMarkers[cidx] = false
        end
        D[k] == 0.0 && error("zero pivot")
        Dinv[k] = 1.0 / D[k]
    end
    return count(D .> 0)
end

# solve L*x = b in place
function lsolve!(n, Lp, Li, Lx, x)
    for i in 1:n
        xi = x[i]
        for j in Lp[i]:(Lp[i+1]-1)
            x[Li[j]] -= Lx[j] * xi
        end
    end
end

# solve L'*x = b in place
function ltsolve!(n, Lp, Li, Lx, x)
    for i in n:-1:1
        s = x[i]
        for j in Lp[i]:(Lp[i+1]-1)
            s -= Lx[j] * x[Li[j]]
        end
        x[i] = s
    end
end

function solve!(n, Lp, Li, Lx, Dinv, x)
    lsolve!(n, Lp, Li, Lx, x)
    x .*= Dinv
    ltsolve!(n, Lp, Li, Lx, x)
    return x
end

# y = A*x for symmetric A stored as its upper triangle
function symv(n, Ap, Ai, Ax, x)
    y = zeros(n)
    for j in 1:n
        for p in Ap[j]:(Ap[j+1]-1)
            i = Ai[p]
            y[i] += Ax[p] * x[j]
            if i != j
                y[j] += Ax[p] * x[i]
            end
        end
    end
    return y
end

# quasi-definite test matrix (upper triangle), 6x6
n = 6
Ap = [1, 2, 4, 6, 8, 11, 14]
Ai = [1, 1, 2, 2, 3, 1, 4, 3, 4, 5, 2, 5, 6]
Ax = [4.0, 1.0, 5.0, 0.5, 3.0, 0.3, 6.0, -1.0, 0.2, -4.0, 0.7, 0.4, -3.0]

work = zeros(Int, n)
Lnz = zeros(Int, n)
tree = zeros(Int, n)
nnzL = etree!(n, Ap, Ai, work, Lnz, tree)
println("nnz(L) = ", nnzL)
println("etree = ", tree)

Lp = zeros(Int, n + 1)
Li = zeros(Int, nnzL)
Lx = zeros(nnzL)
D = zeros(n)
Dinv = zeros(n)
npos = factor!(n, Ap, Ai, Ax, Lp, Li, Lx, D, Dinv, Lnz, tree)
println("positive pivots = ", npos)
println("D = ", D)

b = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
x = copy(b)
solve!(n, Lp, Li, Lx, Dinv, x)
println("x = ", x)
r = symv(n, Ap, Ai, Ax, x) .- b
println("max residual = ", maximum(abs.(r)))
