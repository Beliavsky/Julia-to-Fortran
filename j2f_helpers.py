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

helper("j2f_cumsum_i", """
pure function j2f_cumsum_i(x) result(y)
   ! Julia cumsum() for an integer vector
   integer, intent(in) :: x(:)
   integer :: y(size(x))
   integer :: i
   if (size(x) == 0) return
   y(1) = x(1)
   do i = 2, size(x)
      y(i) = y(i-1) + x(i)
   end do
end function j2f_cumsum_i
""")

helper("j2f_cumprod_i", """
pure function j2f_cumprod_i(x) result(y)
   ! Julia cumprod() for an integer vector
   integer, intent(in) :: x(:)
   integer :: y(size(x))
   integer :: i
   if (size(x) == 0) return
   y(1) = x(1)
   do i = 2, size(x)
      y(i) = y(i-1) * x(i)
   end do
end function j2f_cumprod_i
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
   ! Julia string(x) for a Float64: the shortest digits that read back as x,
   ! in plain decimal form for 1e-4 <= |x| < 1e6, else as d.ddde[-]n
   use, intrinsic :: ieee_arithmetic, only: ieee_is_nan, ieee_is_finite
   real(dp), intent(in) :: x
   character(len=:), allocatable :: s
   character(len=40) :: buf, fmt
   character(len=20) :: digits
   real(dp) :: y
   integer :: p, e, ios, k, n
   if (ieee_is_nan(x)) then
      s = "NaN"
      return
   end if
   if (.not. ieee_is_finite(x)) then
      s = merge("-Inf", " Inf", x < 0.0_dp)
      s = trim(adjustl(s))
      return
   end if
   if (x == 0.0_dp) then
      s = merge("-0.0", " 0.0", sign(1.0_dp, x) < 0.0_dp)
      s = trim(adjustl(s))
      return
   end if
   do p = 1, 17
      write(fmt, "(a,i0,a)") "(es30.", p - 1, "e4)"
      write(buf, fmt) abs(x)
      read(buf, *, iostat=ios) y
      if (y == abs(x)) exit
   end do
   buf = adjustl(buf)
   k = index(buf, "E")
   read(buf(k+1:), *) e
   digits = buf(1:1) // buf(3:k-1)
   if (p == 1) digits = buf(1:1)
   n = len_trim(digits)
   do while (n > 1 .and. digits(n:n) == "0")
      n = n - 1
   end do
   if (e >= -4 .and. e < 6) then
      if (e >= 0) then
         if (n <= e + 1) then
            s = digits(1:n) // repeat("0", e + 1 - n) // ".0"
         else
            s = digits(1:e+1) // "." // digits(e+2:n)
         end if
      else
         s = "0." // repeat("0", -e - 1) // digits(1:n)
      end if
   else
      if (n == 1) then
         s = digits(1:1) // ".0"
      else
         s = digits(1:1) // "." // digits(2:n)
      end if
      write(buf, "(i0)") e
      s = s // "e" // trim(buf)
   end if
   if (x < 0.0_dp) s = "-" // s
end function j2f_str_r
""")

helper("j2f_show_r", """
function j2f_show_r(a) result(s)
   ! Julia string(v) for a Float64 vector: [1.0, 2.5]
   real(dp), intent(in) :: a(:)
   character(len=:), allocatable :: s
   integer :: i
   s = "["
   do i = 1, size(a)
      if (i > 1) s = s // ", "
      s = s // j2f_str_r(a(i))
   end do
   s = s // "]"
end function j2f_show_r
""", deps=["j2f_str_r"])

helper("j2f_show_i", """
function j2f_show_i(a) result(s)
   ! Julia string(v) for an Int vector: [1, 2]
   integer, intent(in) :: a(:)
   character(len=:), allocatable :: s
   character(len=32) :: buf
   integer :: i
   s = "["
   do i = 1, size(a)
      if (i > 1) s = s // ", "
      write(buf, "(i0)") a(i)
      s = s // trim(buf)
   end do
   s = s // "]"
end function j2f_show_i
""")

helper("j2f_show_l", """
function j2f_show_l(a) result(s)
   ! Julia string(v) for a Bool vector: Bool[1, 0]
   logical, intent(in) :: a(:)
   character(len=:), allocatable :: s
   integer :: i
   s = "Bool["
   do i = 1, size(a)
      if (i > 1) s = s // ", "
      s = s // merge("1", "0", a(i))
   end do
   s = s // "]"
end function j2f_show_l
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

helper("j2f_round", """
elemental function j2f_round(x) result(r)
   ! Julia round(x): to the nearest integer, ties to even
   use, intrinsic :: ieee_arithmetic, only: ieee_rint
   real(dp), intent(in) :: x
   real(dp) :: r
   r = ieee_rint(x)
end function j2f_round
""")

helper("j2f_quantiles", """
function j2f_quantiles(x, p) result(q)
   ! Statistics.quantile at several probabilities
   real(dp), intent(in) :: x(:), p(:)
   real(dp) :: q(size(p))
   integer :: i
   do i = 1, size(p)
      q(i) = j2f_quantile(x, p(i))
   end do
end function j2f_quantiles
""", deps=["j2f_quantile"])

helper("j2f_log1p", """
elemental function j2f_log1p(x) result(r)
   ! Julia log1p(x) = log(1 + x), accurate for small x
   real(dp), intent(in) :: x
   real(dp) :: r, u
   u = 1.0_dp + x
   if (u == 1.0_dp) then
      r = x
   else
      r = log(u) * (x / (u - 1.0_dp))
   end if
end function j2f_log1p
""")

helper("j2f_expm1", """
elemental function j2f_expm1(x) result(r)
   ! Julia expm1(x) = exp(x) - 1, accurate for small x
   real(dp), intent(in) :: x
   real(dp) :: r, u
   u = exp(x)
   if (u == 1.0_dp) then
      r = x
   else if (u - 1.0_dp == -1.0_dp) then
      r = -1.0_dp
   else
      r = (u - 1.0_dp) * x / log(u)
   end if
end function j2f_expm1
""")

helper("j2f_gcd", """
elemental function j2f_gcd(a, b) result(r)
   ! Julia gcd(a, b) (nonnegative)
   integer, intent(in) :: a, b
   integer :: r, x, y, t
   x = abs(a)
   y = abs(b)
   do while (y /= 0)
      t = mod(x, y)
      x = y
      y = t
   end do
   r = x
end function j2f_gcd
""")

helper("j2f_lcm", """
elemental function j2f_lcm(a, b) result(r)
   ! Julia lcm(a, b)
   integer, intent(in) :: a, b
   integer :: r
   if (a == 0 .or. b == 0) then
      r = 0
   else
      r = abs(a / j2f_gcd(a, b) * b)
   end if
end function j2f_lcm
""", deps=["j2f_gcd"])

helper("j2f_factorial", """
elemental function j2f_factorial(n) result(r)
   ! Julia factorial(n) for an integer n
   integer, intent(in) :: n
   integer :: r, i
   r = 1
   do i = 2, n
      r = r * i
   end do
end function j2f_factorial
""")

helper("j2f_binomial", """
elemental function j2f_binomial(n, k) result(r)
   ! Julia binomial(n, k)
   integer, intent(in) :: n, k
   integer :: r, i, kk
   if (k < 0 .or. k > n) then
      r = 0
      return
   end if
   kk = min(k, n - k)
   r = 1
   do i = 1, kk
      r = r * (n - kk + i) / i
   end do
end function j2f_binomial
""")

helper("j2f_nextpow", """
elemental function j2f_nextpow(a, x) result(r)
   ! Julia nextpow(a, x): the smallest a^n >= x
   integer, intent(in) :: a, x
   integer :: r
   r = 1
   do while (r < x)
      r = r * a
   end do
end function j2f_nextpow
""")

helper("j2f_prevpow", """
elemental function j2f_prevpow(a, x) result(r)
   ! Julia prevpow(a, x): the largest a^n <= x
   integer, intent(in) :: a, x
   integer :: r
   r = 1
   do while (r * a <= x)
      r = r * a
   end do
end function j2f_prevpow
""")

helper("j2f_median", """
function j2f_median(x) result(m)
   ! Statistics.median
   real(dp), intent(in) :: x(:)
   real(dp) :: m
   real(dp) :: y(size(x))
   integer :: n
   y = j2f_sort_r(x)
   n = size(y)
   if (mod(n, 2) == 1) then
      m = y((n + 1) / 2)
   else
      m = (y(n / 2) + y(n / 2 + 1)) / 2.0_dp
   end if
end function j2f_median
""", deps=["j2f_sort_r"])

helper("j2f_var", """
pure function j2f_var(x, corrected) result(v)
   ! Statistics.var (corrected: divide by n - 1)
   real(dp), intent(in) :: x(:)
   logical, intent(in) :: corrected
   real(dp) :: v, m
   m = sum(x) / size(x)
   v = sum((x - m)**2)
   if (corrected) then
      v = v / (size(x) - 1)
   else
      v = v / size(x)
   end if
end function j2f_var
""")

helper("j2f_cov", """
pure function j2f_cov(x, y, corrected) result(c)
   ! Statistics.cov of two vectors
   real(dp), intent(in) :: x(:), y(:)
   logical, intent(in) :: corrected
   real(dp) :: c
   c = sum((x - sum(x) / size(x)) * (y - sum(y) / size(y)))
   if (corrected) then
      c = c / (size(x) - 1)
   else
      c = c / size(x)
   end if
end function j2f_cov
""")

helper("j2f_covm", """
pure function j2f_covm(a, corrected) result(c)
   ! Statistics.cov of a matrix: columns are variables
   real(dp), intent(in) :: a(:,:)
   logical, intent(in) :: corrected
   real(dp) :: c(size(a, 2), size(a, 2))
   integer :: i, j
   do j = 1, size(a, 2)
      do i = 1, size(a, 2)
         c(i, j) = j2f_cov(a(:, i), a(:, j), corrected)
      end do
   end do
end function j2f_covm
""", deps=["j2f_cov"])

helper("j2f_cor", """
pure function j2f_cor(x, y) result(c)
   ! Statistics.cor of two vectors
   real(dp), intent(in) :: x(:), y(:)
   real(dp) :: c, dx(size(x)), dy(size(y))
   dx = x - sum(x) / size(x)
   dy = y - sum(y) / size(y)
   c = sum(dx * dy) / sqrt(sum(dx**2) * sum(dy**2))
end function j2f_cor
""")

helper("j2f_corm", """
pure function j2f_corm(a) result(c)
   ! Statistics.cor of a matrix: columns are variables
   real(dp), intent(in) :: a(:,:)
   real(dp) :: c(size(a, 2), size(a, 2))
   integer :: i, j
   do j = 1, size(a, 2)
      do i = 1, size(a, 2)
         c(i, j) = j2f_cor(a(:, i), a(:, j))
      end do
   end do
end function j2f_corm
""", deps=["j2f_cor"])

helper("j2f_quantile", """
function j2f_quantile(x, p) result(q)
   ! Statistics.quantile (Julia's default: linear interpolation, type 7)
   real(dp), intent(in) :: x(:), p
   real(dp) :: q, h, y(size(x))
   integer :: lo
   y = j2f_sort_r(x)
   h = (size(y) - 1) * p + 1.0_dp
   lo = max(1, min(size(y), floor(h)))
   if (lo >= size(y)) then
      q = y(size(y))
   else
      q = y(lo) + (h - lo) * (y(lo + 1) - y(lo))
   end if
end function j2f_quantile
""", deps=["j2f_sort_r"])

helper("j2f_char_len", """
pure function j2f_char_len(c) result(n)
   ! bytes in the UTF-8 character whose first byte is c
   character, intent(in) :: c
   integer :: n, b
   b = iachar(c)
   if (b < 128) then
      n = 1
   else if (b >= 240) then
      n = 4
   else if (b >= 224) then
      n = 3
   else if (b >= 192) then
      n = 2
   else
      n = 1
   end if
end function j2f_char_len
""")

helper("j2f_char_at", """
function j2f_char_at(s, i) result(c)
   ! Julia s[i]: the (UTF-8) character starting at byte i
   character(len=*), intent(in) :: s
   integer, intent(in) :: i
   character(len=:), allocatable :: c
   c = s(i:min(len(s), i + j2f_char_len(s(i:i)) - 1))
end function j2f_char_at
""", deps=["j2f_char_len"])

helper("j2f_length", """
pure function j2f_length(s) result(n)
   ! Julia length(s): the number of (UTF-8) characters
   character(len=*), intent(in) :: s
   integer :: n, i
   n = 0
   do i = 1, len(s)
      if (iand(iachar(s(i:i)), 192) /= 128) n = n + 1
   end do
end function j2f_length
""")

helper("j2f_lastindex", """
pure function j2f_lastindex(s) result(i)
   ! Julia lastindex(s): the byte index of the last character
   character(len=*), intent(in) :: s
   integer :: i
   i = len(s)
   do while (i > 1)
      if (iand(iachar(s(i:i)), 192) /= 128) exit
      i = i - 1
   end do
end function j2f_lastindex
""")

helper("j2f_nextind", """
pure function j2f_nextind(s, i) result(j)
   ! Julia nextind(s, i): the byte index of the next character
   character(len=*), intent(in) :: s
   integer, intent(in) :: i
   integer :: j
   j = i + 1
   do while (j <= len(s))
      if (iand(iachar(s(j:j)), 192) /= 128) exit
      j = j + 1
   end do
end function j2f_nextind
""")

helper("j2f_prevind", """
pure function j2f_prevind(s, i) result(j)
   ! Julia prevind(s, i): the byte index of the previous character
   character(len=*), intent(in) :: s
   integer, intent(in) :: i
   integer :: j
   j = i - 1
   do while (j > 1)
      if (iand(iachar(s(j:j)), 192) /= 128) exit
      j = j - 1
   end do
end function j2f_prevind
""")

helper("j2f_codepoint", """
pure function j2f_codepoint(c) result(k)
   ! Julia Int(c): the Unicode code point of a (UTF-8) character
   character(len=*), intent(in) :: c
   integer :: k, i, n, b
   b = iachar(c(1:1))
   if (b < 128) then
      k = b
      return
   else if (b >= 240) then
      n = 4
      k = iand(b, 7)
   else if (b >= 224) then
      n = 3
      k = iand(b, 15)
   else
      n = 2
      k = iand(b, 31)
   end if
   do i = 2, min(n, len(c))
      k = k * 64 + iand(iachar(c(i:i)), 63)
   end do
end function j2f_codepoint
""")

helper("j2f_char_of", """
pure function j2f_char_of(k) result(c)
   ! Julia Char(k): the UTF-8 encoding of code point k
   integer, intent(in) :: k
   character(len=:), allocatable :: c
   if (k < 128) then
      c = achar(k)
   else if (k < 2048) then
      c = achar(192 + k / 64) // achar(128 + iand(k, 63))
   else if (k < 65536) then
      c = achar(224 + k / 4096) // achar(128 + iand(k / 64, 63)) // achar(128 + iand(k, 63))
   else
      c = achar(240 + k / 262144) // achar(128 + iand(k / 4096, 63)) // achar(128 + iand(k / 64, 63)) &
         // achar(128 + iand(k, 63))
   end if
end function j2f_char_of
""")

helper("j2f_is_space", """
elemental function j2f_is_space(c) result(r)
   ! Julia isspace for an ASCII character
   character, intent(in) :: c
   logical :: r
   r = c == " " .or. (iachar(c) >= 9 .and. iachar(c) <= 13)
end function j2f_is_space
""")

helper("j2f_strip", """
function j2f_strip(s) result(t)
   ! Julia strip(s): without leading and trailing white space
   character(len=*), intent(in) :: s
   character(len=:), allocatable :: t
   integer :: i, j
   i = 1
   j = len(s)
   do while (i <= j)
      if (.not. j2f_is_space(s(i:i))) exit
      i = i + 1
   end do
   do while (j >= i)
      if (.not. j2f_is_space(s(j:j))) exit
      j = j - 1
   end do
   t = s(i:j)
end function j2f_strip
""", deps=["j2f_is_space"])

helper("j2f_lstrip", """
function j2f_lstrip(s) result(t)
   ! Julia lstrip(s)
   character(len=*), intent(in) :: s
   character(len=:), allocatable :: t
   integer :: i
   i = 1
   do while (i <= len(s))
      if (.not. j2f_is_space(s(i:i))) exit
      i = i + 1
   end do
   t = s(i:)
end function j2f_lstrip
""", deps=["j2f_is_space"])

helper("j2f_rstrip", """
function j2f_rstrip(s) result(t)
   ! Julia rstrip(s)
   character(len=*), intent(in) :: s
   character(len=:), allocatable :: t
   integer :: j
   j = len(s)
   do while (j >= 1)
      if (.not. j2f_is_space(s(j:j))) exit
      j = j - 1
   end do
   t = s(1:j)
end function j2f_rstrip
""", deps=["j2f_is_space"])

helper("j2f_chomp", """
function j2f_chomp(s) result(t)
   ! Julia chomp(s): without one trailing newline
   character(len=*), intent(in) :: s
   character(len=:), allocatable :: t
   t = s
   if (len(t) > 0) then
      if (t(len(t):len(t)) == achar(10)) t = t(1:len(t)-1)
   end if
   if (len(t) > 0) then
      if (t(len(t):len(t)) == achar(13)) t = t(1:len(t)-1)
   end if
end function j2f_chomp
""")

helper("j2f_upper", """
function j2f_upper(s) result(t)
   ! Julia uppercase(s) (ASCII letters)
   character(len=*), intent(in) :: s
   character(len=:), allocatable :: t
   integer :: i, k
   t = s
   do i = 1, len(t)
      k = iachar(t(i:i))
      if (k >= 97 .and. k <= 122) t(i:i) = achar(k - 32)
   end do
end function j2f_upper
""")

helper("j2f_lower", """
function j2f_lower(s) result(t)
   ! Julia lowercase(s) (ASCII letters)
   character(len=*), intent(in) :: s
   character(len=:), allocatable :: t
   integer :: i, k
   t = s
   do i = 1, len(t)
      k = iachar(t(i:i))
      if (k >= 65 .and. k <= 90) t(i:i) = achar(k + 32)
   end do
end function j2f_lower
""")

helper("j2f_startswith", """
pure function j2f_startswith(s, p) result(r)
   ! Julia startswith(s, p)
   character(len=*), intent(in) :: s, p
   logical :: r
   r = .false.
   if (len(p) <= len(s)) r = s(1:len(p)) == p
end function j2f_startswith
""")

helper("j2f_endswith", """
pure function j2f_endswith(s, p) result(r)
   ! Julia endswith(s, p)
   character(len=*), intent(in) :: s, p
   logical :: r
   r = .false.
   if (len(p) <= len(s)) r = s(len(s)-len(p)+1:) == p
end function j2f_endswith
""")

helper("j2f_replace", """
function j2f_replace(s, a, b) result(t)
   ! Julia replace(s, a => b): every occurrence of a
   character(len=*), intent(in) :: s, a, b
   character(len=:), allocatable :: t
   integer :: i, k
   t = ""
   i = 1
   if (len(a) == 0) then
      t = s
      return
   end if
   do
      k = index(s(i:), a)
      if (k == 0) exit
      t = t // s(i:i+k-2) // b
      i = i + k - 1 + len(a)
   end do
   t = t // s(i:)
end function j2f_replace
""")

helper("j2f_split", """
function j2f_split(s, delim) result(parts)
   ! Julia split(s[, delim]): without delim, on runs of white space
   character(len=*), intent(in) :: s
   character(len=*), intent(in), optional :: delim
   type(j2f_string), allocatable :: parts(:)
   integer :: i, j, k
   allocate(parts(0))
   if (present(delim)) then
      i = 1
      do
         k = index(s(i:), delim)
         if (k == 0) exit
         parts = [parts, j2f_string(s(i:i+k-2))]
         i = i + k - 1 + len(delim)
      end do
      parts = [parts, j2f_string(s(i:))]
   else
      i = 1
      do
         do while (i <= len(s))
            if (.not. j2f_is_space(s(i:i))) exit
            i = i + 1
         end do
         if (i > len(s)) exit
         j = i
         do while (j <= len(s))
            if (j2f_is_space(s(j:j))) exit
            j = j + 1
         end do
         parts = [parts, j2f_string(s(i:j-1))]
         i = j
      end do
   end if
end function j2f_split
""", deps=["j2f_string", "j2f_is_space"])

helper("j2f_join", """
function j2f_join(parts, sep) result(t)
   ! Julia join(parts, sep)
   type(j2f_string), intent(in) :: parts(:)
   character(len=*), intent(in) :: sep
   character(len=:), allocatable :: t
   integer :: i
   t = ""
   do i = 1, size(parts)
      if (i > 1) t = t // sep
      t = t // parts(i)%s
   end do
end function j2f_join
""", deps=["j2f_string"])

helper("j2f_join_i", """
function j2f_join_i(a, sep) result(t)
   ! Julia join(v, sep) for integers
   integer, intent(in) :: a(:)
   character(len=*), intent(in) :: sep
   character(len=:), allocatable :: t
   character(len=32) :: buf
   integer :: i
   t = ""
   do i = 1, size(a)
      if (i > 1) t = t // sep
      write(buf, "(i0)") a(i)
      t = t // trim(buf)
   end do
end function j2f_join_i
""")

helper("j2f_join_r", """
function j2f_join_r(a, sep) result(t)
   ! Julia join(v, sep) for floats
   real(dp), intent(in) :: a(:)
   character(len=*), intent(in) :: sep
   character(len=:), allocatable :: t
   integer :: i
   t = ""
   do i = 1, size(a)
      if (i > 1) t = t // sep
      t = t // j2f_str_r(a(i))
   end do
end function j2f_join_r
""", deps=["j2f_str_r"])

helper("j2f_parse_i", """
function j2f_parse_i(s, base) result(k)
   ! Julia parse(Int, s; base)
   character(len=*), intent(in) :: s
   integer, intent(in) :: base
   integer :: k, i, d, sgn, ios
   character(len=:), allocatable :: t
   t = trim(adjustl(s))
   if (base == 10) then
      read(t, *, iostat=ios) k
      if (ios /= 0) error stop "parse: invalid integer"
      return
   end if
   k = 0
   sgn = 1
   i = 1
   if (t(1:1) == "-") then
      sgn = -1
      i = 2
   end if
   do i = i, len(t)
      d = index("0123456789abcdefghijklmnopqrstuvwxyz", t(i:i)) - 1
      if (d < 0) d = index("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ", t(i:i)) - 1
      if (d < 0 .or. d >= base) error stop "parse: invalid digit"
      k = k * base + d
   end do
   k = sgn * k
end function j2f_parse_i
""")

helper("j2f_parse_r", """
function j2f_parse_r(s) result(x)
   ! Julia parse(Float64, s)
   character(len=*), intent(in) :: s
   real(dp) :: x
   integer :: ios
   read(s, *, iostat=ios) x
   if (ios /= 0) error stop "parse: invalid number"
end function j2f_parse_r
""")

helper("j2f_can_parse_i", """
function j2f_can_parse_i(s) result(ok)
   ! whether Julia tryparse(Int, s) gives a number
   character(len=*), intent(in) :: s
   logical :: ok
   integer :: k, ios, i
   character(len=:), allocatable :: t
   t = trim(adjustl(s))
   ok = len(t) > 0
   do i = 1, len(t)
      if (index("0123456789", t(i:i)) == 0 .and. .not. (i == 1 .and. index("+-", t(i:i)) > 0)) ok = .false.
   end do
   if (ok) then
      read(t, *, iostat=ios) k
      ok = ios == 0
   end if
end function j2f_can_parse_i
""")

helper("j2f_can_parse_r", """
function j2f_can_parse_r(s) result(ok)
   ! whether Julia tryparse(Float64, s) gives a number
   character(len=*), intent(in) :: s
   logical :: ok
   real(dp) :: x
   integer :: ios
   ok = len_trim(s) > 0 .and. verify(trim(adjustl(s)), "0123456789+-.eE") == 0
   if (ok) then
      read(s, *, iostat=ios) x
      ok = ios == 0
   end if
end function j2f_can_parse_r
""")

helper("j2f_parse_iv", """
function j2f_parse_iv(a) result(k)
   ! Julia parse.(Int, strings)
   type(j2f_string), intent(in) :: a(:)
   integer :: k(size(a))
   integer :: i
   do i = 1, size(a)
      k(i) = j2f_parse_i(a(i)%s, 10)
   end do
end function j2f_parse_iv
""", deps=["j2f_string", "j2f_parse_i"])

helper("j2f_parse_rv", """
function j2f_parse_rv(a) result(x)
   ! Julia parse.(Float64, strings)
   type(j2f_string), intent(in) :: a(:)
   real(dp) :: x(size(a))
   integer :: i
   do i = 1, size(a)
      x(i) = j2f_parse_r(a(i)%s)
   end do
end function j2f_parse_rv
""", deps=["j2f_string", "j2f_parse_r"])

helper("j2f_readline", """
function j2f_readline() result(s)
   ! Julia readline(): the next line of standard input, without the newline
   character(len=:), allocatable :: s
   character(len=256) :: buf
   integer :: ios, n
   s = ""
   do
      read(*, "(a)", advance="no", iostat=ios, size=n) buf
      s = s // buf(1:n)
      if (ios /= 0) exit
   end do
end function j2f_readline
""")

helper("j2f_args", """
function j2f_args() result(a)
   ! Julia ARGS: the command-line arguments
   type(j2f_string), allocatable :: a(:)
   integer(kind(0)) :: i, n   ! (get_command_argument takes default integers)
   character(len=:), allocatable :: buf
   allocate(a(command_argument_count()))
   do i = 1, size(a)
      call get_command_argument(i, length=n)
      allocate(character(len=n) :: buf)
      call get_command_argument(i, buf)
      a(i)%s = buf
      deallocate(buf)
   end do
end function j2f_args
""", deps=["j2f_string"])

helper("j2f_unique_i", """
pure function j2f_unique_i(a) result(u)
   ! Julia unique(a) / Set(a): the distinct elements, in first-seen order
   integer, intent(in) :: a(:)
   integer, allocatable :: u(:)
   integer :: i
   allocate(u(0))
   do i = 1, size(a)
      if (.not. any(u == a(i))) u = [u, a(i)]
   end do
end function j2f_unique_i
""")

helper("j2f_unique_r", """
pure function j2f_unique_r(a) result(u)
   ! Julia unique(a) / Set(a): the distinct elements, in first-seen order
   real(dp), intent(in) :: a(:)
   real(dp), allocatable :: u(:)
   integer :: i
   allocate(u(0))
   do i = 1, size(a)
      if (.not. any(u == a(i))) u = [u, a(i)]
   end do
end function j2f_unique_r
""")

helper("j2f_union_i", """
pure function j2f_union_i(a, b) result(u)
   ! Julia union(a, b)
   integer, intent(in) :: a(:), b(:)
   integer, allocatable :: u(:)
   u = j2f_unique_i([a, b])
end function j2f_union_i
""", deps=["j2f_unique_i"])

helper("j2f_union_r", """
pure function j2f_union_r(a, b) result(u)
   ! Julia union(a, b)
   real(dp), intent(in) :: a(:), b(:)
   real(dp), allocatable :: u(:)
   u = j2f_unique_r([a, b])
end function j2f_union_r
""", deps=["j2f_unique_r"])

helper("j2f_intersect_i", """
pure function j2f_intersect_i(a, b) result(u)
   ! Julia intersect(a, b)
   integer, intent(in) :: a(:), b(:)
   integer, allocatable :: u(:)
   integer :: i
   allocate(u(0))
   do i = 1, size(a)
      if (any(b == a(i)) .and. .not. any(u == a(i))) u = [u, a(i)]
   end do
end function j2f_intersect_i
""")

helper("j2f_intersect_r", """
pure function j2f_intersect_r(a, b) result(u)
   ! Julia intersect(a, b)
   real(dp), intent(in) :: a(:), b(:)
   real(dp), allocatable :: u(:)
   integer :: i
   allocate(u(0))
   do i = 1, size(a)
      if (any(b == a(i)) .and. .not. any(u == a(i))) u = [u, a(i)]
   end do
end function j2f_intersect_r
""")

helper("j2f_setdiff_i", """
pure function j2f_setdiff_i(a, b) result(u)
   ! Julia setdiff(a, b)
   integer, intent(in) :: a(:), b(:)
   integer, allocatable :: u(:)
   integer :: i
   allocate(u(0))
   do i = 1, size(a)
      if (.not. any(b == a(i)) .and. .not. any(u == a(i))) u = [u, a(i)]
   end do
end function j2f_setdiff_i
""")

helper("j2f_setdiff_r", """
pure function j2f_setdiff_r(a, b) result(u)
   ! Julia setdiff(a, b)
   real(dp), intent(in) :: a(:), b(:)
   real(dp), allocatable :: u(:)
   integer :: i
   allocate(u(0))
   do i = 1, size(a)
      if (.not. any(b == a(i)) .and. .not. any(u == a(i))) u = [u, a(i)]
   end do
end function j2f_setdiff_r
""")

helper("j2f_chol_new", """
function j2f_chol_new(a) result(f)
   ! Julia cholesky(A)
   real(dp), intent(in) :: a(:,:)
   type(j2f_chol) :: f
   f%L = j2f_cholesky(a)
end function j2f_chol_new
""", deps=["j2f_cholesky"])

helper("j2f_chol_solve", """
function j2f_chol_solve(f, b) result(x)
   ! Julia F \\ b for a Cholesky factorization: L*L'*x = b
   type(j2f_chol), intent(in) :: f
   real(dp), intent(in) :: b(:)
   real(dp) :: x(size(b)), y(size(b))
   integer :: i, n
   n = size(b)
   do i = 1, n
      y(i) = (b(i) - dot_product(f%L(i, 1:i-1), y(1:i-1))) / f%L(i, i)
   end do
   do i = n, 1, -1
      x(i) = (y(i) - dot_product(f%L(i+1:n, i), x(i+1:n))) / f%L(i, i)
   end do
end function j2f_chol_solve
""")

helper("j2f_lu_new", """
function j2f_lu_new(a) result(f)
   ! Julia lu(A): LU with partial pivoting, A(p,:) = L*U
   real(dp), intent(in) :: a(:,:)
   type(j2f_lu) :: f
   real(dp) :: w(size(a,1), size(a,2)), row(size(a,2))
   integer :: i, j, k, n, piv, t
   n = size(a, 1)
   w = a
   f%p = [(i, i = 1, n)]
   f%sgn = 1
   do k = 1, min(n, size(a, 2))
      piv = k - 1 + maxloc(abs(w(k:n, k)), 1)
      if (piv /= k) then
         row = w(k, :)
         w(k, :) = w(piv, :)
         w(piv, :) = row
         t = f%p(k)
         f%p(k) = f%p(piv)
         f%p(piv) = t
         f%sgn = -f%sgn
      end if
      if (w(k, k) /= 0.0_dp) then
         do i = k + 1, n
            w(i, k) = w(i, k) / w(k, k)
            w(i, k+1:) = w(i, k+1:) - w(i, k) * w(k, k+1:)
         end do
      end if
   end do
   allocate(f%L(n, n), f%U(n, size(a, 2)))
   f%L = 0.0_dp
   f%U = 0.0_dp
   do j = 1, n
      f%L(j, j) = 1.0_dp
      f%L(j+1:, j) = w(j+1:, j)
   end do
   do i = 1, n
      f%U(i, i:) = w(i, i:)
   end do
end function j2f_lu_new
""")

helper("j2f_lu_solve", """
function j2f_lu_solve(f, b) result(x)
   ! Julia F \\ b for an LU factorization
   type(j2f_lu), intent(in) :: f
   real(dp), intent(in) :: b(:)
   real(dp) :: x(size(b)), y(size(b))
   integer :: i, n
   n = size(b)
   do i = 1, n
      y(i) = b(f%p(i)) - dot_product(f%L(i, 1:i-1), y(1:i-1))
   end do
   do i = n, 1, -1
      x(i) = (y(i) - dot_product(f%U(i, i+1:n), x(i+1:n))) / f%U(i, i)
   end do
end function j2f_lu_solve
""")

helper("j2f_lu_det", """
pure function j2f_lu_det(f) result(d)
   ! Julia det(F) for an LU factorization
   type(j2f_lu), intent(in) :: f
   real(dp) :: d
   integer :: i
   d = f%sgn
   do i = 1, size(f%U, 1)
      d = d * f%U(i, i)
   end do
end function j2f_lu_det
""")

helper("j2f_qr_new", """
function j2f_qr_new(a) result(f)
   ! Julia qr(A) (thin Q and R, by modified Gram-Schmidt)
   real(dp), intent(in) :: a(:,:)
   type(j2f_qr) :: f
   integer :: j, k, n
   n = size(a, 2)
   f%a = a
   f%Q = a
   allocate(f%R(n, n))
   f%R = 0.0_dp
   do k = 1, n
      f%R(k, k) = norm2(f%Q(:, k))
      f%Q(:, k) = f%Q(:, k) / f%R(k, k)
      do j = k + 1, n
         f%R(k, j) = dot_product(f%Q(:, k), f%Q(:, j))
         f%Q(:, j) = f%Q(:, j) - f%R(k, j) * f%Q(:, k)
      end do
   end do
end function j2f_qr_new
""")

helper("j2f_qr_solve", """
function j2f_qr_solve(f, b) result(x)
   ! Julia F \\ b for a QR factorization: the least-squares solution
   type(j2f_qr), intent(in) :: f
   real(dp), intent(in) :: b(:)
   real(dp) :: x(size(f%R, 2))
   x = j2f_lstsq(f%a, b)
end function j2f_qr_solve
""", deps=["j2f_lstsq"])

helper("j2f_jacobi_eig", """
subroutine j2f_jacobi_eig(a, w, v)
   ! eigenvalues w (ascending) and eigenvectors v of symmetric a (Jacobi)
   real(dp), intent(in) :: a(:,:)
   real(dp), intent(out) :: w(:), v(:,:)
   real(dp) :: b(size(a,1), size(a,1)), c, s, t, theta, tmp(size(a,1)), off
   integer :: i, j, k, n, sweep, m
   n = size(a, 1)
   b = a
   v = 0.0_dp
   do i = 1, n
      v(i, i) = 1.0_dp
   end do
   do sweep = 1, 100
      off = 0.0_dp
      do j = 1, n
         do i = 1, j - 1
            off = off + b(i, j)**2
         end do
      end do
      if (off < 1.0e-30_dp * max(1.0_dp, sum([(b(k, k)**2, k = 1, n)]))) exit
      do j = 2, n
         do i = 1, j - 1
            if (abs(b(i, j)) < tiny(1.0_dp)) cycle
            theta = (b(j, j) - b(i, i)) / (2.0_dp * b(i, j))
            t = sign(1.0_dp, theta) / (abs(theta) + sqrt(theta**2 + 1.0_dp))
            c = 1.0_dp / sqrt(t**2 + 1.0_dp)
            s = t * c
            tmp = b(:, i)
            b(:, i) = c * tmp - s * b(:, j)
            b(:, j) = s * tmp + c * b(:, j)
            tmp = b(i, :)
            b(i, :) = c * tmp - s * b(j, :)
            b(j, :) = s * tmp + c * b(j, :)
            tmp = v(:, i)
            v(:, i) = c * tmp - s * v(:, j)
            v(:, j) = s * tmp + c * v(:, j)
         end do
      end do
   end do
   w = [(b(k, k), k = 1, n)]
   do i = 1, n - 1
      m = i - 1 + minloc(w(i:), 1)
      if (m /= i) then
         t = w(i)
         w(i) = w(m)
         w(m) = t
         tmp = v(:, i)
         v(:, i) = v(:, m)
         v(:, m) = tmp
      end if
   end do
end subroutine j2f_jacobi_eig
""")

helper("j2f_eig_new", """
function j2f_eig_new(a) result(f)
   ! Julia eigen(A) for a symmetric A
   real(dp), intent(in) :: a(:,:)
   type(j2f_eig) :: f
   allocate(f%values(size(a, 1)), f%vectors(size(a, 1), size(a, 1)))
   call j2f_jacobi_eig(a, f%values, f%vectors)
end function j2f_eig_new
""", deps=["j2f_jacobi_eig"])

helper("j2f_eigvals", """
function j2f_eigvals(a) result(w)
   ! Julia eigvals(A) for a symmetric A
   real(dp), intent(in) :: a(:,:)
   real(dp) :: w(size(a, 1)), v(size(a, 1), size(a, 1))
   call j2f_jacobi_eig(a, w, v)
end function j2f_eigvals
""", deps=["j2f_jacobi_eig"])

helper("j2f_svd_new", """
function j2f_svd_new(a) result(f)
   ! Julia svd(A) (thin, singular values descending), from the symmetric
   ! eigenproblem of A'A
   real(dp), intent(in) :: a(:,:)
   type(j2f_svd) :: f
   real(dp) :: w(size(a, 2)), v(size(a, 2), size(a, 2))
   integer :: k, n
   n = size(a, 2)
   call j2f_jacobi_eig(matmul(transpose(a), a), w, v)
   allocate(f%S(n), f%V(n, n), f%U(size(a, 1), n))
   do k = 1, n
      f%S(k) = sqrt(max(w(n - k + 1), 0.0_dp))
      f%V(:, k) = v(:, n - k + 1)
      if (f%S(k) > 0.0_dp) then
         f%U(:, k) = matmul(a, f%V(:, k)) / f%S(k)
      else
         f%U(:, k) = 0.0_dp
      end if
   end do
end function j2f_svd_new
""", deps=["j2f_jacobi_eig"])

helper("j2f_svdvals", """
function j2f_svdvals(a) result(s)
   ! Julia svdvals(A)
   real(dp), intent(in) :: a(:,:)
   real(dp), allocatable :: s(:)
   type(j2f_svd) :: f
   f = j2f_svd_new(a)
   s = f%S
end function j2f_svdvals
""", deps=["j2f_svd_new"])

helper("j2f_rank", """
function j2f_rank(a) result(r)
   ! Julia rank(A): singular values above the default tolerance
   real(dp), intent(in) :: a(:,:)
   integer :: r
   type(j2f_svd) :: f
   f = j2f_svd_new(a)
   if (size(f%S) == 0) then
      r = 0
   else
      r = count(f%S > maxval(shape(a)) * epsilon(1.0_dp) * f%S(1))
   end if
end function j2f_rank
""", deps=["j2f_svd_new"])

helper("j2f_cross", """
pure function j2f_cross(a, b) result(c)
   ! Julia cross(a, b) of 3-vectors
   real(dp), intent(in) :: a(3), b(3)
   real(dp) :: c(3)
   c = [a(2)*b(3) - a(3)*b(2), a(3)*b(1) - a(1)*b(3), a(1)*b(2) - a(2)*b(1)]
end function j2f_cross
""")

helper("j2f_matpow_r", """
pure function j2f_matpow_r(a, k) result(p)
   ! Julia A^k for a square real matrix and an integer k >= 0
   real(dp), intent(in) :: a(:,:)
   integer, intent(in) :: k
   real(dp) :: p(size(a,1), size(a,1))
   integer :: i
   p = 0.0_dp
   do i = 1, size(a, 1)
      p(i, i) = 1.0_dp
   end do
   do i = 1, k
      p = matmul(p, a)
   end do
end function j2f_matpow_r
""")

helper("j2f_matpow_i", """
pure function j2f_matpow_i(a, k) result(p)
   ! Julia A^k for a square integer matrix and an integer k >= 0
   integer, intent(in) :: a(:,:)
   integer, intent(in) :: k
   integer :: p(size(a,1), size(a,1))
   integer :: i
   p = 0
   do i = 1, size(a, 1)
      p(i, i) = 1
   end do
   do i = 1, k
      p = matmul(p, a)
   end do
end function j2f_matpow_i
""")

helper("j2f_frange", """
pure function j2f_frange(a, st, b) result(r)
   ! Julia a:st:b for floats
   real(dp), intent(in) :: a, st, b
   real(dp), allocatable :: r(:)
   integer :: i, n
   n = max(0, floor((b - a) / st * (1.0_dp + 1.0e-14_dp)) + 1)
   r = [(a + (i - 1) * st, i = 1, n)]
end function j2f_frange
""")

helper("j2f_linrange", """
pure function j2f_linrange(a, b, n) result(r)
   ! Julia range(a, b; length = n)
   real(dp), intent(in) :: a, b
   integer, intent(in) :: n
   real(dp) :: r(n)
   integer :: i
   if (n == 1) then
      r = a
   else
      r = [(a + (i - 1) * (b - a) / (n - 1), i = 1, n)]
      r(n) = b
   end if
end function j2f_linrange
""")

helper("j2f_rng_new", """
function j2f_rng_new(seed) result(g)
   ! a generator seeded with seed (MersenneTwister(seed) in Julia; the
   ! numbers differ from Julia's)
   integer, intent(in) :: seed
   type(j2f_rng) :: g
   integer :: i
   g%s = 88172645463325252_8 + int(seed, kind(g%s)) * 2654435761_8
   if (g%s == 0) g%s = 1
   do i = 1, 10
      g%s = ieor(g%s, shiftl(g%s, 13))
      g%s = ieor(g%s, shiftr(g%s, 7))
      g%s = ieor(g%s, shiftl(g%s, 17))
   end do
end function j2f_rng_new
""")

helper("j2f_rand1", """
function j2f_rand1(g) result(x)
   ! Julia rand(rng): a Float64 in [0, 1)
   type(j2f_rng), intent(inout) :: g
   real(dp) :: x
   g%s = ieor(g%s, shiftl(g%s, 13))
   g%s = ieor(g%s, shiftr(g%s, 7))
   g%s = ieor(g%s, shiftl(g%s, 17))
   x = real(shiftr(g%s, 11), dp) * 2.0_dp**(-53)
end function j2f_rand1
""")

helper("j2f_randv", """
function j2f_randv(g, n) result(x)
   ! Julia rand(rng, n)
   type(j2f_rng), intent(inout) :: g
   integer, intent(in) :: n
   real(dp) :: x(n)
   integer :: i
   do i = 1, n
      x(i) = j2f_rand1(g)
   end do
end function j2f_randv
""", deps=["j2f_rand1"])

helper("j2f_randn1", """
function j2f_randn1(g) result(x)
   ! Julia randn(rng): a standard normal number (Box-Muller)
   type(j2f_rng), intent(inout) :: g
   real(dp) :: x, u1, u2
   u1 = 1.0_dp - j2f_rand1(g)
   u2 = j2f_rand1(g)
   x = sqrt(-2.0_dp * log(u1)) * cos(2.0_dp * acos(-1.0_dp) * u2)
end function j2f_randn1
""", deps=["j2f_rand1"])

helper("j2f_randnv", """
function j2f_randnv(g, n) result(x)
   ! Julia randn(rng, n)
   type(j2f_rng), intent(inout) :: g
   integer, intent(in) :: n
   real(dp) :: x(n)
   integer :: i
   do i = 1, n
      x(i) = j2f_randn1(g)
   end do
end function j2f_randnv
""", deps=["j2f_randn1"])

helper("j2f_rand_pick_i", """
function j2f_rand_pick_i(g, c) result(x)
   ! Julia rand(rng, collection): a random element
   type(j2f_rng), intent(inout) :: g
   integer, intent(in) :: c(:)
   integer :: x
   x = c(1 + min(size(c) - 1, int(j2f_rand1(g) * size(c))))
end function j2f_rand_pick_i
""", deps=["j2f_rand1"])

helper("j2f_rand_pick_r", """
function j2f_rand_pick_r(g, c) result(x)
   ! Julia rand(rng, collection): a random element
   type(j2f_rng), intent(inout) :: g
   real(dp), intent(in) :: c(:)
   real(dp) :: x
   x = c(1 + min(size(c) - 1, int(j2f_rand1(g) * size(c))))
end function j2f_rand_pick_r
""", deps=["j2f_rand1"])

helper("j2f_rand_pick_n_i", """
function j2f_rand_pick_n_i(g, c, n) result(x)
   ! Julia rand(rng, collection, n)
   type(j2f_rng), intent(inout) :: g
   integer, intent(in) :: c(:), n
   integer :: x(n), i
   do i = 1, n
      x(i) = j2f_rand_pick_i(g, c)
   end do
end function j2f_rand_pick_n_i
""", deps=["j2f_rand_pick_i"])

helper("j2f_rand_pick_n_r", """
function j2f_rand_pick_n_r(g, c, n) result(x)
   ! Julia rand(rng, collection, n)
   type(j2f_rng), intent(inout) :: g
   real(dp), intent(in) :: c(:)
   integer, intent(in) :: n
   real(dp) :: x(n)
   integer :: i
   do i = 1, n
      x(i) = j2f_rand_pick_r(g, c)
   end do
end function j2f_rand_pick_n_r
""", deps=["j2f_rand_pick_r"])

helper("j2f_shuffle_i", """
subroutine j2f_shuffle_i(g, a)
   ! Julia shuffle!(rng, a) (Fisher-Yates)
   type(j2f_rng), intent(inout) :: g
   integer, intent(inout) :: a(:)
   integer :: i, j, t
   do i = size(a), 2, -1
      j = 1 + min(i - 1, int(j2f_rand1(g) * i))
      t = a(i)
      a(i) = a(j)
      a(j) = t
   end do
end subroutine j2f_shuffle_i
""", deps=["j2f_rand1"])

helper("j2f_shuffle_r", """
subroutine j2f_shuffle_r(g, a)
   ! Julia shuffle!(rng, a) (Fisher-Yates)
   type(j2f_rng), intent(inout) :: g
   real(dp), intent(inout) :: a(:)
   integer :: i, j
   real(dp) :: t
   do i = size(a), 2, -1
      j = 1 + min(i - 1, int(j2f_rand1(g) * i))
      t = a(i)
      a(i) = a(j)
      a(j) = t
   end do
end subroutine j2f_shuffle_r
""", deps=["j2f_rand1"])

helper("j2f_randperm", """
function j2f_randperm(g, n) result(p)
   ! Julia randperm(rng, n)
   type(j2f_rng), intent(inout) :: g
   integer, intent(in) :: n
   integer :: p(n), i
   p = [(i, i = 1, n)]
   call j2f_shuffle_i(g, p)
end function j2f_randperm
""", deps=["j2f_shuffle_i"])

helper("j2f_isequal_r", """
elemental function j2f_isequal_r(a, b) result(r)
   ! Julia isequal(a, b) for floats: -0.0 and 0.0 differ, NaN equals NaN
   use, intrinsic :: ieee_arithmetic, only: ieee_is_nan
   real(dp), intent(in) :: a, b
   logical :: r
   if (ieee_is_nan(a) .or. ieee_is_nan(b)) then
      r = ieee_is_nan(a) .and. ieee_is_nan(b)
   else
      r = a == b .and. (sign(1.0_dp, a) == sign(1.0_dp, b))
   end if
end function j2f_isequal_r
""")

helper("j2f_io_write", """
subroutine j2f_io_write(io, text)
   ! print/write to an IOBuffer
   type(j2f_iobuf), intent(inout) :: io
   character(len=*), intent(in) :: text
   if (.not. allocated(io%s)) io%s = ""
   io%s = io%s // text
end subroutine j2f_io_write
""")

helper("j2f_io_readline", """
subroutine j2f_io_readline(io, line)
   ! readline(io) for an IOBuffer
   type(j2f_iobuf), intent(inout) :: io
   character(len=:), allocatable, intent(out) :: line
   integer :: k
   if (io%pos > len(io%s)) then
      line = ""
      return
   end if
   k = index(io%s(io%pos:), achar(10))
   if (k == 0) then
      line = io%s(io%pos:)
      io%pos = len(io%s) + 1
   else
      line = io%s(io%pos:io%pos+k-2)
      io%pos = io%pos + k
   end if
end subroutine j2f_io_readline
""")

helper("j2f_io_lines", """
function j2f_io_lines(io) result(lines)
   ! eachline(io) for an IOBuffer: the rest of its lines
   type(j2f_iobuf), intent(inout) :: io
   type(j2f_string), allocatable :: lines(:)
   character(len=:), allocatable :: line
   allocate(lines(0))
   do while (io%pos <= len(io%s))
      call j2f_io_readline(io, line)
      lines = [lines, j2f_string(line)]
   end do
end function j2f_io_lines
""", deps=["j2f_string", "j2f_io_readline"])

helper("j2f_readdlm", """
function j2f_readdlm(io, delim) result(a)
   ! DelimitedFiles.readdlm(io, delim, Float64) for an IOBuffer
   type(j2f_iobuf), intent(inout) :: io
   character(len=*), intent(in) :: delim
   real(dp), allocatable :: a(:,:)
   type(j2f_string), allocatable :: rows(:), cells(:)
   character(len=:), allocatable :: line
   integer :: i, j, nc
   allocate(rows(0))
   do while (io%pos <= len(io%s))
      call j2f_io_readline(io, line)
      if (len_trim(line) > 0) rows = [rows, j2f_string(line)]
   end do
   nc = 0
   if (size(rows) > 0) then
      cells = j2f_split(rows(1)%s, delim)
      nc = size(cells)
   end if
   allocate(a(size(rows), nc))
   do i = 1, size(rows)
      cells = j2f_split(rows(i)%s, delim)
      do j = 1, nc
         a(i, j) = j2f_parse_r(cells(j)%s)
      end do
   end do
end function j2f_readdlm
""", deps=["j2f_string", "j2f_io_readline", "j2f_split", "j2f_parse_r"])

helper("j2f_writedlm_i", """
subroutine j2f_writedlm_i(io, a, delim)
   ! DelimitedFiles.writedlm(io, A, delim) for an integer matrix
   type(j2f_iobuf), intent(inout) :: io
   integer, intent(in) :: a(:,:)
   character(len=*), intent(in) :: delim
   character(len=32) :: buf
   integer :: i, j
   if (.not. allocated(io%s)) io%s = ""
   do i = 1, size(a, 1)
      do j = 1, size(a, 2)
         write(buf, "(i0)") a(i, j)
         if (j > 1) io%s = io%s // delim
         io%s = io%s // trim(buf)
      end do
      io%s = io%s // achar(10)
   end do
end subroutine j2f_writedlm_i
""")

helper("j2f_writedlm_r", """
subroutine j2f_writedlm_r(io, a, delim)
   ! DelimitedFiles.writedlm(io, A, delim) for a real matrix
   type(j2f_iobuf), intent(inout) :: io
   real(dp), intent(in) :: a(:,:)
   character(len=*), intent(in) :: delim
   integer :: i, j
   if (.not. allocated(io%s)) io%s = ""
   do i = 1, size(a, 1)
      do j = 1, size(a, 2)
         if (j > 1) io%s = io%s // delim
         io%s = io%s // j2f_str_r(a(i, j))
      end do
      io%s = io%s // achar(10)
   end do
end subroutine j2f_writedlm_r
""", deps=["j2f_str_r"])

helper("j2f_date", """
pure function j2f_date(y, m, d) result(n)
   ! Dates.Date(y, m, d) as Julia's day number (Date(1,1,1) is 1)
   integer, intent(in) :: y, m, d
   integer :: n, yy, mm, era, yoe, doy, doe
   yy = y
   mm = m
   if (mm <= 2) yy = yy - 1
   era = (yy - modulo(yy, 400)) / 400
   yoe = yy - era * 400
   if (mm > 2) then
      doy = (153 * (mm - 3) + 2) / 5 + d - 1
   else
      doy = (153 * (mm + 9) + 2) / 5 + d - 1
   end if
   doe = yoe * 365 + yoe / 4 - yoe / 100 + doy
   n = era * 146097 + doe - 719468 + 719163
end function j2f_date
""")

helper("j2f_date_ymd", """
pure subroutine j2f_date_ymd(n, y, m, d)
   ! the year, month and day of Julia day number n
   integer, intent(in) :: n
   integer, intent(out) :: y, m, d
   integer :: z, era, doe, yoe, doy, mp
   z = n - 719163 + 719468
   era = (z - modulo(z, 146097)) / 146097
   doe = z - era * 146097
   yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365
   y = yoe + era * 400
   doy = doe - (365 * yoe + yoe / 4 - yoe / 100)
   mp = (5 * doy + 2) / 153
   d = doy - (153 * mp + 2) / 5 + 1
   if (mp < 10) then
      m = mp + 3
   else
      m = mp - 9
   end if
   if (m <= 2) y = y + 1
end subroutine j2f_date_ymd
""")

helper("j2f_date_year", """
pure function j2f_date_year(n) result(y)
   integer, intent(in) :: n
   integer :: y, m, d
   call j2f_date_ymd(n, y, m, d)
end function j2f_date_year
""", deps=["j2f_date_ymd"])

helper("j2f_date_month", """
pure function j2f_date_month(n) result(m)
   integer, intent(in) :: n
   integer :: y, m, d
   call j2f_date_ymd(n, y, m, d)
end function j2f_date_month
""", deps=["j2f_date_ymd"])

helper("j2f_date_day", """
pure function j2f_date_day(n) result(d)
   integer, intent(in) :: n
   integer :: y, m, d
   call j2f_date_ymd(n, y, m, d)
end function j2f_date_day
""", deps=["j2f_date_ymd"])

helper("j2f_isleapyear", """
elemental function j2f_isleapyear(y) result(r)
   ! Dates.isleapyear
   integer, intent(in) :: y
   logical :: r
   r = (mod(y, 4) == 0 .and. mod(y, 100) /= 0) .or. mod(y, 400) == 0
end function j2f_isleapyear
""")

helper("j2f_date_addmonths", """
pure function j2f_date_addmonths(n, k) result(r)
   ! date + Month(k): the same day of the month, or the month's last day
   integer, intent(in) :: n, k
   integer :: r, y, m, d, t, last
   integer, parameter :: mdays(12) = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
   call j2f_date_ymd(n, y, m, d)
   t = (y * 12 + m - 1) + k
   y = (t - modulo(t, 12)) / 12
   m = modulo(t, 12) + 1
   last = mdays(m)
   if (m == 2 .and. ((mod(y, 4) == 0 .and. mod(y, 100) /= 0) .or. mod(y, 400) == 0)) last = 29
   r = j2f_date(y, m, min(d, last))
end function j2f_date_addmonths
""", deps=["j2f_date_ymd", "j2f_date"])

helper("j2f_date_str", """
function j2f_date_str(n) result(s)
   ! string(date): yyyy-mm-dd
   integer, intent(in) :: n
   character(len=:), allocatable :: s
   character(len=10) :: buf
   integer :: y, m, d
   call j2f_date_ymd(n, y, m, d)
   write(buf, "(i4.4,'-',i2.2,'-',i2.2)") y, m, d
   s = buf
end function j2f_date_str
""", deps=["j2f_date_ymd"])

helper("j2f_rat", """
pure function j2f_rat(a, b) result(r)
   ! Julia a//b: a rational in lowest terms
   integer, intent(in) :: a, b
   type(j2f_rational) :: r
   integer :: g
   g = j2f_gcd(a, b)
   if (g == 0) g = 1
   r%num = a / g
   r%den = b / g
   if (r%den < 0) then
      r%num = -r%num
      r%den = -r%den
   end if
end function j2f_rat
""", deps=["j2f_gcd"])

helper("j2f_rat_ops", """
pure function j2f_rat_add(a, b) result(r)
   type(j2f_rational), intent(in) :: a, b
   type(j2f_rational) :: r
   r = j2f_rat(a%num * b%den + b%num * a%den, a%den * b%den)
end function j2f_rat_add

pure function j2f_rat_sub(a, b) result(r)
   type(j2f_rational), intent(in) :: a, b
   type(j2f_rational) :: r
   r = j2f_rat(a%num * b%den - b%num * a%den, a%den * b%den)
end function j2f_rat_sub

pure function j2f_rat_mul(a, b) result(r)
   type(j2f_rational), intent(in) :: a, b
   type(j2f_rational) :: r
   r = j2f_rat(a%num * b%num, a%den * b%den)
end function j2f_rat_mul

pure function j2f_rat_div(a, b) result(r)
   type(j2f_rational), intent(in) :: a, b
   type(j2f_rational) :: r
   r = j2f_rat(a%num * b%den, a%den * b%num)
end function j2f_rat_div

pure function j2f_rat_eq(a, b) result(r)
   type(j2f_rational), intent(in) :: a, b
   logical :: r
   r = a%num == b%num .and. a%den == b%den
end function j2f_rat_eq

pure function j2f_rat_lt(a, b) result(r)
   type(j2f_rational), intent(in) :: a, b
   logical :: r
   r = a%num * b%den < b%num * a%den
end function j2f_rat_lt
""", deps=["j2f_rat"])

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

helper("j2f_time_ns", """
function j2f_time_ns() result(ns)
   ! time_ns(): a clock reading in nanoseconds
   integer(selected_int_kind(18)) :: ns, now, rate
   call system_clock(now, rate)
   ns = int(real(now, kind(1.0d0)) / real(rate, kind(1.0d0)) * 1.0d9, selected_int_kind(18))
end function j2f_time_ns
""")

helper("j2f_evalpoly", """
pure function j2f_evalpoly(x, p) result(y)
   ! evalpoly(x, p): p(1) + p(2)*x + p(3)*x^2 + ... by Horner's rule
   real(dp), intent(in) :: x, p(:)
   real(dp) :: y
   integer :: k
   y = 0.0_dp
   do k = size(p), 1, -1
      y = p(k) + x * y
   end do
end function j2f_evalpoly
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
        todo.extend(d for d in DEPS.get(h, []) if d not in ("sparse", "j2f_string"))
    return out


def needs_sparse(names):
    return any("sparse" in DEPS.get(h, []) for h in names)
