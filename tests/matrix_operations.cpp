#include "../matrix/matrix.hpp"

#include <cassert>

#ifdef NDEBUG
# error "Tests require assertions to be enabled"
#endif

static void check(const matrix& mat, const float *expected)
{
	for (size_t r = 0; r < mat.get_row(); r++)
		for (size_t c = 0; c < mat.get_col(); c++)
			assert(mat.at(r, c) == expected[r * mat.get_col() + c]);
}

int main(void)
{
	float		a[]  = {1, 2, 3, 4, 5, 6};
	float		at[] = {1, 4, 2, 5, 3, 6};

	float		b[]  = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
	float		bt[] = {1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12};

	float		out[8];

	matrix		A[] = {matrix(a, 2, 3), matrix(at, 3, 2).transpose()};
	matrix		B[] = {matrix(b, 3, 4), matrix(bt, 4, 3).transpose()};
	matrix		C[] = {matrix(out, 2, 4), matrix(out, 4, 2).transpose()};

	const float expected_mul[] = {38, 44, 50, 56, 83, 98, 113, 128};

	// matrix multiplication: all eight layout combinations
	for (size_t i = 0; i < 2; i++)
		for (size_t j = 0; j < 2; j++)
			for (size_t k = 0; k < 2; k++)
			{
				for (size_t n = 0; n < 8; n++)
					out[n] = -1.0f;

				mat_mul(A[i], B[j], C[k]);
				check(C[k], expected_mul);
			}

	float		row[] = {10, 20, 30};
	float		col[] = {10, 20};

	matrix		row_vec(row, 1, 3);
	matrix		col_vec(col, 2, 1);

	const float	expected_row_sum[] = {6, 15};
	const float	expected_col_sum[] = {5, 7, 9};
	const float	expected_row_add[] = {11, 22, 33, 14, 25, 36};
	const float	expected_col_add[] = {21, 32, 43, 34, 45, 56};

	// reductions and broadcasting: both matrix layouts
	for (size_t i = 0; i < 2; i++)
	{
		float	rs[2] = {};
		float	cs[3] = {};

		matrix	row_sum(rs, 2, 1);
		matrix	col_sum(cs, 1, 3);

		mat_row_sum(A[i], row_sum);
		check(row_sum, expected_row_sum);

		mat_col_sum(A[i], col_sum);
		check(col_sum, expected_col_sum);

		mat_add_row_vec(A[i], row_vec);
		check(A[i], expected_row_add);

		mat_add_col_vec(A[i], col_vec);
		check(A[i], expected_col_add);
	}

	return (0);
}
