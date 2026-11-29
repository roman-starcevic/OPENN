#include "../matrix/matrix.hpp"

#include <cassert>

#ifdef NDEBUG
# error "Tests require assertions to be enabled"
#endif

#ifdef DEBUG_MODE

	static void test_invalid_matrix(float *data, size_t rows, size_t cols)
	{
		try
		{
			matrix m(data, rows, cols);
			assert(false);
		}
		catch (const std::runtime_error&)
		{	}
	}

	// for const and non-const matrix
	template <typename M>
	static void test_invalid_access(M& m, size_t row, size_t col)
	{
		try
		{
			(void)m.at(row, col);
			assert(false);
		}
		catch (const std::runtime_error&)
		{	}
	}

#endif

int main(void)
{
	float	data[] = {0, 1, 2, 3, 4, 5};

	matrix	m(data, 2, 3);
	matrix	mt = m.transpose();
	matrix	empty;

	assert(empty.empty());
	assert(mt.get_row() == 3 && mt.get_col() == 2);
	assert(m.size_floats() == 6);
	assert(mt.size_bytes() == 6 * sizeof(float));
	assert(m.contiguous_rows() && !m.contiguous_cols());
	assert(!mt.contiguous_rows() && mt.contiguous_cols());
	assert(mt.get_data() == data);

	for (uint16_t r = 0; r < 2; r++)
	{
		for (uint16_t c = 0; c < 3; c++)
		{
			assert(m.at(r, c) == data[r * 3 + c]);
			assert(mt.at(c, r) == data[r * 3 + c]);
		}
	}

	mt.at(2, 1) = 42.0f;
	assert(data[5] == 42.0f);

	#ifdef DEBUG_MODE
		test_invalid_matrix(NULL, 1, 1); // NULL addr

		test_invalid_matrix(data, 0, 1); // out of bounds 0
		test_invalid_matrix(data, 1, 0);

		test_invalid_matrix(data, MAX_ROWS + 1, 1); // out of legitimate bounds
		test_invalid_matrix(data, 1, MAX_COLS + 1);

		test_invalid_access(m, 2, 0); // out of bounds
		test_invalid_access(m, 0, 3);

		const matrix& cm = m;

		test_invalid_access(cm, 2, 0); // const access error
		test_invalid_access(cm, 0, 3);
	#endif

	return (0);
}
