"""j2f_helpers.py -- Fortran helper procedures emitted by julia_to_fortran.py
when the translated code needs them.

Each entry of HELPERS is the source of one module procedure; DEPS lists the
other helpers (or the sparse_csc type, "sparse") an entry uses. The dense
linear algebra helpers are small self-contained routines so that the output
compiles without LAPACK; for production use replace them with LAPACK calls
(dgesv, dgetrf/dgetri, dpotrf), as noted in each one.
"""

HELPERS = {}
DEPS = {}


def helper(name, code, deps=()):
    HELPERS[name] = code.strip("\n")
    DEPS[name] = list(deps)


helper("j2f_sign", """
elemental function j2f_sign(x) result(s)
   ! Julia sign(): -1, 0 or 1 with the type of x
   real(dp), intent(in) :: x
   real(dp) :: s
   if (x > 0.0_dp) then
      s = 1.0_dp
   else if (x < 0.0_dp) then
      s = -1.0_dp
   else
      s = 0.0_dp
   end if
end function j2f_sign
""")

helper("j2f_isign", """
elemental function j2f_isign(x) result(s)
   ! Julia sign() for integers
   integer, intent(in) :: x
   integer :: s
   s = merge(1, merge(-1, 0, x < 0), x > 0)
end function j2f_isign
""")

helper("j2f_cumsum", """
pure function j2f_cumsum(x) result(y)
   ! Julia cumsum() for a real vector
   real(dp), intent(in) :: x(:)
   real(dp) :: y(size(x))
   integer :: i
   if (size(x) == 0) return
   y(1) = x(1)
   do i = 2, size(x)
      y(i) = y(i-1) + x(i)
   end do
end function j2f_cumsum
""")

helper("j2f_cumprod", """
pure function j2f_cumprod(x) result(y)
   ! Julia cumprod() for a real vector
   real(dp), intent(in) :: x(:)
   real(dp) :: y(size(x))
   integer :: i
   if (size(x) == 0) return
   y(1) = x(1)
   do i = 2, size(x)
      y(i) = y(i-1) * x(i)
   end do
end function j2f_cumprod
""")

helper("j2f_range", """
pure function j2f_range(first, last, step) result(r)
   ! Julia first:step:last as an integer vector
   integer, intent(in) :: first, last
   integer, intent(in), optional :: step
   integer, allocatable :: r(:)
   integer :: i, s
   s = 1
   if (present(step)) s = step
   r = [(i, i = first, last, s)]
end function j2f_range
""")

helper("j2f_fld", """
elemental function j2f_fld(a, b) result(q)
   ! Julia fld(): integer division rounding toward -infinity
   integer, intent(in) :: a, b
   integer :: q
   q = (a - modulo(a, b)) / b
end function j2f_fld
""")

helper("j2f_cld", """
elemental function j2f_cld(a, b) result(q)
   ! Julia cld(): integer division rounding toward +infinity
   integer, intent(in) :: a, b
   integer :: q
   q = -((-a - modulo(-a, b)) / b)
end function j2f_cld
""")

# ---- strings

helper("j2f_str_r", """
function j2f_str_r(x) result(s)
   ! Julia string(x) for a real (Fortran's g0 format, not Julia's shortest form)
   real(dp), intent(in) :: x
   character(len=:), allocatable :: s
   character(len=64) :: buf
   write(buf, "(g0)") x
   s = trim(adjustl(buf))
end function j2f_str_r
""")

helper("j2f_str_i", """
function j2f_str_i(x) result(s)
   ! Julia string(x) for an integer
   integer, intent(in) :: x
   character(len=:), allocatable :: s
   character(len=32) :: buf
   write(buf, "(i0)") x
   s = trim(buf)
end function j2f_str_i
""")

helper("j2f_str_l", """
function j2f_str_l(x) result(s)
   ! Julia string(x) for a logical
   logical, intent(in) :: x
   character(len=:), allocatable :: s
   if (x) then
      s = "true"
   else
      s = "false"
   end if
end function j2f_str_l
""")

# ---- sorting

helper("j2f_sortperm_r", """
function j2f_sortperm_r(x, rev) result(p)
   ! Julia sortperm() for a real vector: a stable merge sort of the indices
   real(dp), intent(in) :: x(:)
   logical, intent(in), optional :: rev
   integer :: p(size(x))
   integer :: tmp(size(x))
   integer :: i, n, width, lo, mid, hi, a, b, k
   logical :: desc
   desc = .false.
   if (present(rev)) desc = rev
   n = size(x)
   p = [(i, i = 1, n)]
   width = 1
   do while (width < n)
      lo = 1
      do while (lo <= n)
         mid = min(lo + width - 1, n)
         hi = min(lo + 2*width - 1, n)
         a = lo
         b = mid + 1
         do k = lo, hi
            if (a <= mid .and. b <= hi) then
               if (merge(x(p(b)) > x(p(a)), x(p(b)) < x(p(a)), desc)) then
                  tmp(k) = p(b)
                  b = b + 1
               else
                  tmp(k) = p(a)
                  a = a + 1
               end if
            else if (a <= mid) then
               tmp(k) = p(a)
               a = a + 1
            else
               tmp(k) = p(b)
               b = b + 1
            end if
         end do
         lo = lo + 2*width
      end do
      p = tmp
      width = 2*width
   end do
end function j2f_sortperm_r
""")

helper("j2f_sortperm_i", """
function j2f_sortperm_i(x, rev) result(p)
   ! Julia sortperm() for an integer vector (stable)
   integer, intent(in) :: x(:)
   logical, intent(in), optional :: rev
   integer :: p(size(x))
   p = j2f_sortperm_r(real(x, dp), rev)
end function j2f_sortperm_i
""", deps=["j2f_sortperm_r"])

helper("j2f_sort_r", """
function j2f_sort_r(x, rev) result(y)
   ! Julia sort() for a real vector
   real(dp), intent(in) :: x(:)
   logical, intent(in), optional :: rev
   real(dp) :: y(size(x))
   y = x(j2f_sortperm_r(x, rev))
end function j2f_sort_r
""", deps=["j2f_sortperm_r"])

helper("j2f_sort_i", """
function j2f_sort_i(x, rev) result(y)
   ! Julia sort() for an integer vector
   integer, intent(in) :: x(:)
   logical, intent(in), optional :: rev
   integer :: y(size(x))
   y = x(j2f_sortperm_i(x, rev))
end function j2f_sort_i
""", deps=["j2f_sortperm_i"])

# ---- dense linear algebra

helper("j2f_lstsq", """
function j2f_lstsq(a, b) result(x)
   ! Julia A \\ b for a non-square matrix, by Householder QR:
   ! more rows than columns: the least-squares solution, minimizing ||A x - b||;
   ! fewer rows than columns: the minimum-norm solution of A x = b.
   ! A must have full rank (Julia's pivoted QR also handles rank-deficient A).
   ! For production use call LAPACK dgels (full rank) or dgelsy instead.
   real(dp), intent(in) :: a(:,:), b(:)
   real(dp) :: x(size(a,2))
   real(dp), allocatable :: r(:,:), v(:,:), y(:)
   real(dp) :: alpha, vv, tol
   integer :: m, n, p, q, k, j
   m = size(a, 1)
   n = size(a, 2)
   ! factor the tall matrix: A itself (m >= n) or A' (m < n)
   if (m >= n) then
      r = a
   else
      r = transpose(a)
   end if
   p = size(r, 1)
   q = size(r, 2)
   allocate(v(p, q))
   v = 0.0_dp
   do k = 1, q
      alpha = norm2(r(k:p, k))
      if (r(k, k) > 0.0_dp) alpha = -alpha
      v(k:p, k) = r(k:p, k)
      v(k, k) = v(k, k) - alpha
      vv = dot_product(v(k:p, k), v(k:p, k))
      if (vv > 0.0_dp) then
         do j = k, q
            r(k:p, j) = r(k:p, j) - (2.0_dp * dot_product(v(k:p, k), r(k:p, j)) / vv) * v(k:p, k)
         end do
      end if
   end do
   tol = 1000 * epsilon(1.0_dp) * maxval(abs([(r(k, k), k = 1, q)]))
   do k = 1, q
      if (abs(r(k, k)) <= tol) error stop "j2f_lstsq: matrix does not have full rank"
   end do
   if (m >= n) then
      ! x = R \\ (Q' b)
      y = b
      do k = 1, q
         vv = dot_product(v(k:p, k), v(k:p, k))
         if (vv > 0.0_dp) y(k:p) = y(k:p) - (2.0_dp * dot_product(v(k:p, k), y(k:p)) / vv) * v(k:p, k)
      end do
      do k = n, 1, -1
         x(k) = (y(k) - dot_product(r(k, k+1:n), x(k+1:n))) / r(k, k)
      end do
   else
      ! A' = Q R, so x = Q [R' \\ b; 0]
      allocate(y(p))
      y = 0.0_dp
      do k = 1, m
         y(k) = (b(k) - dot_product(r(1:k-1, k), y(1:k-1))) / r(k, k)
      end do
      do k = q, 1, -1
         vv = dot_product(v(k:p, k), v(k:p, k))
         if (vv > 0.0_dp) y(k:p) = y(k:p) - (2.0_dp * dot_product(v(k:p, k), y(k:p)) / vv) * v(k:p, k)
      end do
      x = y
   end if
end function j2f_lstsq
""")

helper("j2f_solve", """
function j2f_solve(a, b) result(x)
   ! Julia A \\ b: for a square matrix, Gaussian elimination with partial
   ! pivoting; otherwise least squares (j2f_lstsq).
   ! For production use call LAPACK dgesv (or dgels) instead.
   real(dp), intent(in) :: a(:,:), b(:)
   real(dp) :: x(size(a,2))
   real(dp) :: m(size(a,1), size(a,2)), t
   integer :: i, k, p, n
   if (size(a, 1) /= size(a, 2)) then
      x = j2f_lstsq(a, b)
      return
   end if
   n = size(a, 1)
   m = a
   x = b
   do k = 1, n - 1
      p = maxloc(abs(m(k:n, k)), 1) + k - 1
      if (p /= k) then
         m([k, p], :) = m([p, k], :)
         x([k, p]) = x([p, k])
      end if
      if (m(k, k) == 0.0_dp) error stop "j2f_solve: singular matrix"
      do i = k + 1, n
         t = m(i, k) / m(k, k)
         m(i, k:n) = m(i, k:n) - t * m(k, k:n)
         x(i) = x(i) - t * x(k)
      end do
   end do
   do i = n, 1, -1
      x(i) = (x(i) - dot_product(m(i, i+1:n), x(i+1:n))) / m(i, i)
   end do
end function j2f_solve
""", deps=["j2f_lstsq"])

helper("j2f_solve_m", """
function j2f_solve_m(a, b) result(x)
   ! Julia A \\ B for a matrix B: for a square A, Gaussian elimination with
   ! partial pivoting on all columns at once; otherwise least squares.
   ! For production use call LAPACK dgesv instead.
   real(dp), intent(in) :: a(:,:), b(:,:)
   real(dp) :: x(size(a,2), size(b,2))
   real(dp) :: m(size(a,1), size(a,2)), t
   integer :: i, k, p, n
   if (size(a, 1) /= size(a, 2)) then
      ! non-square: least squares for each column (refactors A each time)
      do k = 1, size(b, 2)
         x(:, k) = j2f_lstsq(a, b(:, k))
      end do
      return
   end if
   n = size(a, 1)
   m = a
   x = b
   do k = 1, n - 1
      p = maxloc(abs(m(k:n, k)), 1) + k - 1
      if (p /= k) then
         m([k, p], :) = m([p, k], :)
         x([k, p], :) = x([p, k], :)
      end if
      if (m(k, k) == 0.0_dp) error stop "j2f_solve_m: singular matrix"
      do i = k + 1, n
         t = m(i, k) / m(k, k)
         m(i, k:n) = m(i, k:n) - t * m(k, k:n)
         x(i, :) = x(i, :) - t * x(k, :)
      end do
   end do
   do i = n, 1, -1
      x(i, :) = (x(i, :) - matmul(m(i, i+1:n), x(i+1:n, :))) / m(i, i)
   end do
end function j2f_solve_m
""", deps=["j2f_lstsq"])

helper("j2f_hcat_r", """
pure function j2f_hcat_r(a, b) result(c)
   ! Julia hcat(A, B) / [A B] for real matrices with the same number of rows
   real(dp), intent(in) :: a(:,:), b(:,:)
   real(dp) :: c(size(a,1), size(a,2) + size(b,2))
   c(:, 1:size(a,2)) = a
   c(:, size(a,2)+1:) = b
end function j2f_hcat_r
""")

helper("j2f_vcat_r", """
pure function j2f_vcat_r(a, b) result(c)
   ! Julia vcat(A, B) / [A; B] for real matrices with the same number of columns
   real(dp), intent(in) :: a(:,:), b(:,:)
   real(dp) :: c(size(a,1) + size(b,1), size(a,2))
   c(1:size(a,1), :) = a
   c(size(a,1)+1:, :) = b
end function j2f_vcat_r
""")

helper("j2f_hcat_i", """
pure function j2f_hcat_i(a, b) result(c)
   ! Julia hcat(A, B) / [A B] for integer matrices
   integer, intent(in) :: a(:,:), b(:,:)
   integer :: c(size(a,1), size(a,2) + size(b,2))
   c(:, 1:size(a,2)) = a
   c(:, size(a,2)+1:) = b
end function j2f_hcat_i
""")

helper("j2f_vcat_i", """
pure function j2f_vcat_i(a, b) result(c)
   ! Julia vcat(A, B) / [A; B] for integer matrices
   integer, intent(in) :: a(:,:), b(:,:)
   integer :: c(size(a,1) + size(b,1), size(a,2))
   c(1:size(a,1), :) = a
   c(size(a,1)+1:, :) = b
end function j2f_vcat_i
""")

helper("j2f_triu", """
pure function j2f_triu(a, k) result(u)
   ! Julia triu(A, k) for a dense matrix: zero the entries below diagonal k
   real(dp), intent(in) :: a(:,:)
   integer, intent(in) :: k
   real(dp) :: u(size(a,1), size(a,2))
   integer :: i, j
   do j = 1, size(a, 2)
      do i = 1, size(a, 1)
         if (j - i >= k) then
            u(i, j) = a(i, j)
         else
            u(i, j) = 0.0_dp
         end if
      end do
   end do
end function j2f_triu
""")

helper("j2f_tril", """
pure function j2f_tril(a, k) result(l)
   ! Julia tril(A, k) for a dense matrix: zero the entries above diagonal k
   real(dp), intent(in) :: a(:,:)
   integer, intent(in) :: k
   real(dp) :: l(size(a,1), size(a,2))
   integer :: i, j
   do j = 1, size(a, 2)
      do i = 1, size(a, 1)
         if (j - i <= k) then
            l(i, j) = a(i, j)
         else
            l(i, j) = 0.0_dp
         end if
      end do
   end do
end function j2f_tril
""")

helper("j2f_inv", """
function j2f_inv(a) result(ai)
   ! Julia inv(A): Gauss-Jordan elimination with partial pivoting.
   ! For production use call LAPACK dgetrf and dgetri instead.
   real(dp), intent(in) :: a(:,:)
   real(dp) :: ai(size(a,1), size(a,1))
   real(dp) :: m(size(a,1), 2*size(a,1))
   integer :: i, k, p, n
   n = size(a, 1)
   m = 0.0_dp
   m(:, 1:n) = a
   do i = 1, n
      m(i, n + i) = 1.0_dp
   end do
   do k = 1, n
      p = maxloc(abs(m(k:n, k)), 1) + k - 1
      if (p /= k) m([k, p], :) = m([p, k], :)
      if (m(k, k) == 0.0_dp) error stop "j2f_inv: singular matrix"
      m(k, :) = m(k, :) / m(k, k)
      do i = 1, n
         if (i /= k) m(i, :) = m(i, :) - m(i, k) * m(k, :)
      end do
   end do
   ai = m(:, n+1:2*n)
end function j2f_inv
""")

helper("j2f_det", """
function j2f_det(a) result(d)
   ! Julia det(A) by LU factorization with partial pivoting
   real(dp), intent(in) :: a(:,:)
   real(dp) :: d
   real(dp) :: m(size(a,1), size(a,2))
   integer :: i, k, p, n
   n = size(a, 1)
   m = a
   d = 1.0_dp
   do k = 1, n
      p = maxloc(abs(m(k:n, k)), 1) + k - 1
      if (p /= k) then
         m([k, p], :) = m([p, k], :)
         d = -d
      end if
      d = d * m(k, k)
      if (m(k, k) == 0.0_dp) return
      do i = k + 1, n
         m(i, k:n) = m(i, k:n) - m(i, k) / m(k, k) * m(k, k:n)
      end do
   end do
end function j2f_det
""")

helper("j2f_cholesky", """
function j2f_cholesky(a) result(l)
   ! Julia cholesky(A).L: lower triangular L with A = L*L'.
   ! For production use call LAPACK dpotrf instead.
   real(dp), intent(in) :: a(:,:)
   real(dp) :: l(size(a,1), size(a,1))
   integer :: i, j, n
   n = size(a, 1)
   l = 0.0_dp
   do j = 1, n
      l(j, j) = a(j, j) - dot_product(l(j, 1:j-1), l(j, 1:j-1))
      if (l(j, j) <= 0.0_dp) error stop "j2f_cholesky: matrix is not positive definite"
      l(j, j) = sqrt(l(j, j))
      do i = j + 1, n
         l(i, j) = (a(i, j) - dot_product(l(i, 1:j-1), l(j, 1:j-1))) / l(j, j)
      end do
   end do
end function j2f_cholesky
""")

helper("j2f_eye", """
pure function j2f_eye(n) result(e)
   ! Julia Matrix(1.0I, n, n): the n by n identity matrix
   integer, intent(in) :: n
   real(dp) :: e(n, n)
   integer :: i
   e = 0.0_dp
   do i = 1, n
      e(i, i) = 1.0_dp
   end do
end function j2f_eye
""")

helper("j2f_diag", """
pure function j2f_diag(a) result(d)
   ! Julia diag(A): the main diagonal of a matrix
   real(dp), intent(in) :: a(:,:)
   real(dp) :: d(min(size(a,1), size(a,2)))
   integer :: i
   do i = 1, size(d)
      d(i) = a(i, i)
   end do
end function j2f_diag
""")

helper("j2f_diagm", """
pure function j2f_diagm(v) result(a)
   ! Julia Diagonal(v) or diagm(v) as a dense matrix
   real(dp), intent(in) :: v(:)
   real(dp) :: a(size(v), size(v))
   integer :: i
   a = 0.0_dp
   do i = 1, size(v)
      a(i, i) = v(i)
   end do
end function j2f_diagm
""")

helper("j2f_kron", """
pure function j2f_kron(a, b) result(c)
   ! Julia kron(A, B) for matrices
   real(dp), intent(in) :: a(:,:), b(:,:)
   real(dp) :: c(size(a,1)*size(b,1), size(a,2)*size(b,2))
   integer :: i, j, mb, nb
   mb = size(b, 1)
   nb = size(b, 2)
   do j = 1, size(a, 2)
      do i = 1, size(a, 1)
         c((i-1)*mb+1:i*mb, (j-1)*nb+1:j*nb) = a(i, j) * b
      end do
   end do
end function j2f_kron
""")

helper("j2f_symmetric", """
pure function j2f_symmetric(a, upper) result(s)
   ! Julia Symmetric(A, :U) (upper = .true.) or Symmetric(A, :L) as a dense
   ! matrix: the chosen triangle mirrored into the other one
   real(dp), intent(in) :: a(:,:)
   logical, intent(in) :: upper
   real(dp) :: s(size(a,1), size(a,2))
   integer :: i, j
   do j = 1, size(a, 2)
      do i = 1, size(a, 1)
         if ((upper .and. i <= j) .or. (.not. upper .and. i >= j)) then
            s(i, j) = a(i, j)
         else
            s(i, j) = a(j, i)
         end if
      end do
   end do
end function j2f_symmetric
""")

helper("j2f_searchsortedfirst_r", """
pure function j2f_searchsortedfirst_r(v, x) result(k)
   ! Julia searchsortedfirst(v, x): index of the first element >= x in the
   ! sorted vector v (size(v) + 1 if there is none)
   real(dp), intent(in) :: v(:), x
   integer :: k, lo, hi, mid
   lo = 1
   hi = size(v) + 1
   do while (lo < hi)
      mid = (lo + hi) / 2
      if (v(mid) < x) then
         lo = mid + 1
      else
         hi = mid
      end if
   end do
   k = lo
end function j2f_searchsortedfirst_r
""")

helper("j2f_searchsortedfirst_i", """
pure function j2f_searchsortedfirst_i(v, x) result(k)
   ! Julia searchsortedfirst(v, x) for an integer vector
   integer, intent(in) :: v(:), x
   integer :: k, lo, hi, mid
   lo = 1
   hi = size(v) + 1
   do while (lo < hi)
      mid = (lo + hi) / 2
      if (v(mid) < x) then
         lo = mid + 1
      else
         hi = mid
      end if
   end do
   k = lo
end function j2f_searchsortedfirst_i
""")

helper("j2f_searchsortedlast_r", """
pure function j2f_searchsortedlast_r(v, x) result(k)
   ! Julia searchsortedlast(v, x): index of the last element <= x in the
   ! sorted vector v (0 if there is none)
   real(dp), intent(in) :: v(:), x
   integer :: k, lo, hi, mid
   lo = 1
   hi = size(v) + 1
   do while (lo < hi)
      mid = (lo + hi) / 2
      if (v(mid) <= x) then
         lo = mid + 1
      else
         hi = mid
      end if
   end do
   k = lo - 1
end function j2f_searchsortedlast_r
""")

helper("j2f_searchsortedlast_i", """
pure function j2f_searchsortedlast_i(v, x) result(k)
   ! Julia searchsortedlast(v, x) for an integer vector
   integer, intent(in) :: v(:), x
   integer :: k, lo, hi, mid
   lo = 1
   hi = size(v) + 1
   do while (lo < hi)
      mid = (lo + hi) / 2
      if (v(mid) <= x) then
         lo = mid + 1
      else
         hi = mid
      end if
   end do
   k = lo - 1
end function j2f_searchsortedlast_i
""")

# ---- sparse matrices (type sparse_csc)

helper("j2f_dense_to_sparse", """
function j2f_dense_to_sparse(d) result(a)
   ! Julia sparse(A) for a dense matrix: store its nonzero entries
   real(dp), intent(in) :: d(:,:)
   type(sparse_csc) :: a
   integer :: i, j, q
   a%m = size(d, 1)
   a%n = size(d, 2)
   allocate(a%colptr(a%n + 1), a%rowval(count(d /= 0.0_dp)), a%nzval(count(d /= 0.0_dp)))
   q = 0
   a%colptr(1) = 1
   do j = 1, a%n
      do i = 1, a%m
         if (d(i, j) /= 0.0_dp) then
            q = q + 1
            a%rowval(q) = i
            a%nzval(q) = d(i, j)
         end if
      end do
      a%colptr(j + 1) = q + 1
   end do
end function j2f_dense_to_sparse
""", deps=["sparse"])

helper("j2f_dropzeros", """
subroutine j2f_dropzeros(a)
   ! Julia dropzeros!(A): remove stored zeros from a sparse matrix
   type(sparse_csc), intent(inout) :: a
   integer :: j, p, q, start
   q = 0
   do j = 1, a%n
      start = a%colptr(j)
      a%colptr(j) = q + 1
      do p = start, a%colptr(j + 1) - 1
         if (a%nzval(p) /= 0.0_dp) then
            q = q + 1
            a%rowval(q) = a%rowval(p)
            a%nzval(q) = a%nzval(p)
         end if
      end do
   end do
   a%colptr(a%n + 1) = q + 1
   a%rowval = a%rowval(1:q)
   a%nzval = a%nzval(1:q)
end subroutine j2f_dropzeros
""", deps=["sparse"])

helper("j2f_invperm", """
pure function j2f_invperm(p) result(q)
   ! Julia invperm(p): the inverse permutation
   integer, intent(in) :: p(:)
   integer :: q(size(p))
   integer :: i
   do i = 1, size(p)
      q(p(i)) = i
   end do
end function j2f_invperm
""")

helper("j2f_isperm", """
pure function j2f_isperm(p) result(ok)
   ! Julia isperm(p): true if p is a permutation of 1:size(p)
   integer, intent(in) :: p(:)
   logical :: ok
   logical :: seen(size(p))
   integer :: i
   seen = .false.
   ok = .true.
   do i = 1, size(p)
      if (p(i) < 1 .or. p(i) > size(p)) then
         ok = .false.
         return
      end if
      if (seen(p(i))) then
         ok = .false.
         return
      end if
      seen(p(i)) = .true.
   end do
end function j2f_isperm
""")

helper("j2f_sparse_istriu", """
pure function j2f_sparse_istriu(a) result(ok)
   ! Julia istriu(A) for a sparse matrix: no stored entry below the diagonal
   type(sparse_csc), intent(in) :: a
   logical :: ok
   integer :: j, p
   ok = .true.
   do j = 1, a%n
      do p = a%colptr(j), a%colptr(j+1) - 1
         if (a%rowval(p) > j) then
            ok = .false.
            return
         end if
      end do
   end do
end function j2f_sparse_istriu
""", deps=["sparse"])

helper("j2f_amd", """
function j2f_amd(a, dense_scale) result(p)
   ! A fill-reducing ordering of the symmetric matrix whose upper (or lower)
   ! triangle a holds: plain minimum degree, used in place of the AMD library
   ! (approximate minimum degree) that Julia's QDLDL calls. The orderings differ,
   ! but any ordering gives the same solution up to rounding. It keeps a dense
   ! n x n adjacency matrix, so for large problems call SuiteSparse AMD instead.
   type(sparse_csc), intent(in) :: a
   real(dp), intent(in), optional :: dense_scale
   integer :: p(a%n)
   logical, allocatable :: adj(:,:), done(:)
   integer :: n, i, j, k, best, bestdeg, deg, u, v
   integer, allocatable :: nb(:)
   n = a%n
   allocate(adj(n, n), done(n))
   adj = .false.
   done = .false.
   do j = 1, n
      do k = a%colptr(j), a%colptr(j+1) - 1
         i = a%rowval(k)
         if (i /= j) then
            adj(i, j) = .true.
            adj(j, i) = .true.
         end if
      end do
   end do
   do k = 1, n
      best = 0
      bestdeg = huge(0)
      do i = 1, n
         if (done(i)) cycle
         deg = count(adj(:, i) .and. .not. done)
         if (deg < bestdeg) then
            best = i
            bestdeg = deg
         end if
      end do
      p(k) = best
      done(best) = .true.
      ! eliminating best connects its remaining neighbours to each other
      nb = pack([(i, i = 1, n)], adj(:, best) .and. .not. done)
      do u = 1, size(nb)
         do v = 1, size(nb)
            if (u /= v) adj(nb(u), nb(v)) = .true.
         end do
      end do
   end do
   if (present(dense_scale)) continue
end function j2f_amd
""", deps=["sparse"])

helper("j2f_spmv", """
function j2f_spmv(a, x) result(y)
   ! Julia A*x for a sparse matrix
   type(sparse_csc), intent(in) :: a
   real(dp), intent(in) :: x(:)
   real(dp) :: y(a%m)
   integer :: j, p
   y = 0.0_dp
   do j = 1, a%n
      do p = a%colptr(j), a%colptr(j+1) - 1
         y(a%rowval(p)) = y(a%rowval(p)) + a%nzval(p) * x(j)
      end do
   end do
end function j2f_spmv
""", deps=["sparse"])

helper("j2f_isapprox", """
elemental function j2f_isapprox(a, b, atol, rtol) result(r)
   ! Julia isapprox(a, b; atol, rtol)
   real(dp), intent(in) :: a, b, atol, rtol
   logical :: r
   r = abs(a - b) <= max(atol, rtol * max(abs(a), abs(b)))
end function j2f_isapprox
""")

helper("j2f_equal_i", """
pure function j2f_equal_i(a, b) result(r)
   ! Julia a == b for integer vectors (same length and elements)
   integer, intent(in) :: a(:), b(:)
   logical :: r
   r = size(a) == size(b)
   if (r) r = all(a == b)
end function j2f_equal_i
""")

helper("j2f_equal_r", """
pure function j2f_equal_r(a, b) result(r)
   ! Julia a == b for real vectors (same length and elements)
   real(dp), intent(in) :: a(:), b(:)
   logical :: r
   r = size(a) == size(b)
   if (r) r = all(a == b)
end function j2f_equal_r
""")

helper("j2f_isqrt", """
elemental function j2f_isqrt(n) result(r)
   ! Julia isqrt(n): the largest integer r with r*r <= n
   integer, intent(in) :: n
   integer :: r
   r = int(sqrt(real(n, dp)))
   do while (r * r > n)
      r = r - 1
   end do
   do while ((r + 1) * (r + 1) <= n)
      r = r + 1
   end do
end function j2f_isqrt
""")

helper("j2f_timer_new", """
function j2f_timer_new() result(t)
   ! TimerOutput(): a timer started now
   type(j2f_timer) :: t
   call system_clock(t%start)
end function j2f_timer_new
""")

helper("j2f_timer_reset", """
subroutine j2f_timer_reset(t)
   ! reset_timer!(t): restart the timer
   type(j2f_timer), intent(inout) :: t
   call system_clock(t%start)
end subroutine j2f_timer_reset
""")

helper("j2f_timer_ns", """
function j2f_timer_ns(t) result(ns)
   ! TimerOutputs.tottime(t): nanoseconds since the timer was made or reset
   type(j2f_timer), intent(in) :: t
   real(dp) :: ns
   integer(selected_int_kind(18)) :: now, rate
   call system_clock(now, rate)
   ns = real(now - t%start, dp) / real(rate, dp) * 1.0e9_dp
end function j2f_timer_ns
""")

helper("j2f_symv_csc", """
function j2f_symv_csc(s, x) result(y)
   ! Julia Symmetric(A, uplo)*x for a sparse A: the entries of the uplo
   ! triangle (and the diagonal) stand for both triangles
   type(j2f_sym_csc), intent(in) :: s
   real(dp), intent(in) :: x(:)
   real(dp) :: y(s%a%m)
   integer :: i, j, p
   y = 0.0_dp
   do j = 1, s%a%n
      do p = s%a%colptr(j), s%a%colptr(j+1) - 1
         i = s%a%rowval(p)
         if (i == j) then
            y(i) = y(i) + s%a%nzval(p) * x(j)
         else if ((i < j) .eqv. (s%uplo == "U")) then
            y(i) = y(i) + s%a%nzval(p) * x(j)
            y(j) = y(j) + s%a%nzval(p) * x(i)
         end if
      end do
   end do
end function j2f_symv_csc
""", deps=["sparse"])

helper("j2f_spmv_t", """
function j2f_spmv_t(a, x) result(y)
   ! Julia A'*x for a sparse matrix
   type(sparse_csc), intent(in) :: a
   real(dp), intent(in) :: x(:)
   real(dp) :: y(a%n)
   integer :: j, p
   do j = 1, a%n
      y(j) = 0.0_dp
      do p = a%colptr(j), a%colptr(j+1) - 1
         y(j) = y(j) + a%nzval(p) * x(a%rowval(p))
      end do
   end do
end function j2f_spmv_t
""", deps=["sparse"])

helper("j2f_sparse_get", """
function j2f_sparse_get(a, i, j) result(v)
   ! Julia A[i, j] for a sparse matrix (zero if not stored)
   type(sparse_csc), intent(in) :: a
   integer, intent(in) :: i, j
   real(dp) :: v
   integer :: p
   v = 0.0_dp
   do p = a%colptr(j), a%colptr(j+1) - 1
      if (a%rowval(p) == i) then
         v = a%nzval(p)
         return
      end if
   end do
end function j2f_sparse_get
""", deps=["sparse"])

helper("j2f_sparse", """
function j2f_sparse(ii, jj, vv, m, n) result(a)
   ! Julia sparse(I, J, V, m, n): build CSC storage from triplets, with the
   ! rows of each column sorted and duplicate entries summed
   integer, intent(in) :: ii(:), jj(:)
   real(dp), intent(in) :: vv(:)
   integer, intent(in) :: m, n
   type(sparse_csc) :: a
   integer :: cnt(n + 1), next(n), k, p, q, j, r
   real(dp) :: tv
   integer :: ti
   integer, allocatable :: rows(:)
   real(dp), allocatable :: vals(:)
   cnt = 0
   do k = 1, size(ii)
      cnt(jj(k) + 1) = cnt(jj(k) + 1) + 1
   end do
   cnt(1) = 1
   do j = 1, n
      cnt(j + 1) = cnt(j + 1) + cnt(j)
   end do
   allocate(rows(size(ii)), vals(size(ii)))
   next = cnt(1:n)
   do k = 1, size(ii)
      j = jj(k)
      rows(next(j)) = ii(k)
      vals(next(j)) = vv(k)
      next(j) = next(j) + 1
   end do
   ! sort each column by row (insertion sort) and sum duplicates
   a%m = m
   a%n = n
   allocate(a%colptr(n + 1), a%rowval(size(ii)), a%nzval(size(ii)))
   q = 0
   a%colptr(1) = 1
   do j = 1, n
      do p = cnt(j) + 1, cnt(j + 1) - 1
         ti = rows(p)
         tv = vals(p)
         r = p - 1
         do while (r >= cnt(j))
            if (rows(r) <= ti) exit
            rows(r + 1) = rows(r)
            vals(r + 1) = vals(r)
            r = r - 1
         end do
         rows(r + 1) = ti
         vals(r + 1) = tv
      end do
      do p = cnt(j), cnt(j + 1) - 1
         if (q >= a%colptr(j)) then
            if (a%rowval(q) == rows(p)) then
               a%nzval(q) = a%nzval(q) + vals(p)
               cycle
            end if
         end if
         q = q + 1
         a%rowval(q) = rows(p)
         a%nzval(q) = vals(p)
      end do
      a%colptr(j + 1) = q + 1
   end do
   a%rowval = a%rowval(1:q)
   a%nzval = a%nzval(1:q)
end function j2f_sparse
""", deps=["sparse"])

helper("j2f_spzeros", """
function j2f_spzeros(m, n) result(a)
   ! Julia spzeros(m, n)
   integer, intent(in) :: m, n
   type(sparse_csc) :: a
   a%m = m
   a%n = n
   allocate(a%colptr(n + 1), a%rowval(0), a%nzval(0))
   a%colptr = 1
end function j2f_spzeros
""", deps=["sparse"])

helper("j2f_sparse_band", """
function j2f_sparse_band(a, upper, k) result(b)
   ! Julia triu(A, k) (upper = .true.) or tril(A, k) for a sparse matrix
   type(sparse_csc), intent(in) :: a
   logical, intent(in) :: upper
   integer, intent(in) :: k
   type(sparse_csc) :: b
   integer :: j, p, q
   logical :: keep
   b%m = a%m
   b%n = a%n
   allocate(b%colptr(a%n + 1), b%rowval(size(a%rowval)), b%nzval(size(a%nzval)))
   q = 0
   b%colptr(1) = 1
   do j = 1, a%n
      do p = a%colptr(j), a%colptr(j+1) - 1
         if (upper) then
            keep = j - a%rowval(p) >= k
         else
            keep = j - a%rowval(p) <= k
         end if
         if (keep) then
            q = q + 1
            b%rowval(q) = a%rowval(p)
            b%nzval(q) = a%nzval(p)
         end if
      end do
      b%colptr(j + 1) = q + 1
   end do
   b%rowval = b%rowval(1:q)
   b%nzval = b%nzval(1:q)
end function j2f_sparse_band
""", deps=["sparse"])

helper("j2f_sparse_dense", """
function j2f_sparse_dense(a) result(d)
   ! Julia Matrix(A) for a sparse matrix
   type(sparse_csc), intent(in) :: a
   real(dp) :: d(a%m, a%n)
   integer :: j, p
   d = 0.0_dp
   do j = 1, a%n
      do p = a%colptr(j), a%colptr(j+1) - 1
         d(a%rowval(p), j) = a%nzval(p)
      end do
   end do
end function j2f_sparse_dense
""", deps=["sparse"])


def closure(names):
    """The helpers in names plus every helper they use."""
    out = set()
    todo = list(names)
    while todo:
        h = todo.pop()
        if h in out:
            continue
        out.add(h)
        todo.extend(d for d in DEPS.get(h, []) if d != "sparse")
    return out


def needs_sparse(names):
    return any("sparse" in DEPS.get(h, []) for h in names)
