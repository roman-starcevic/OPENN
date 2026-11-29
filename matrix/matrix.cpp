#include "matrix.hpp"

matrix::matrix(void)
:	addr_(NULL),
	n_rows_(0), n_cols_(0),
	row_stride_(0), col_stride_(0)
{	}

matrix::matrix(float *memory, size_t n_rows, size_t n_cols)
:	addr_(memory),
	n_rows_(n_rows), n_cols_(n_cols),
	row_stride_(n_cols_), col_stride_(1)
{
	#ifdef DEBUG_MODE
	if (!memory || !n_rows || n_rows > MAX_ROWS || !n_cols || n_cols > MAX_COLS)
		throw std::runtime_error("matrix::constructor() DEBUG_MODE out of bounds or NULL mem");
	#endif
}

// Zero-copy transposition by swapping strides and dimensions.
// a transposition will change the logical memory traversal
// without modifying the physical memory layout
matrix			matrix::transpose(void)	const
{
	matrix		out(*this);
	uint16_t	tmp;

	// swap dimensions
	tmp = out.n_rows_;
	out.n_rows_ = out.n_cols_;
	out.n_cols_ = tmp;

	// swap stride
	tmp = out.row_stride_;
	out.row_stride_ = out.col_stride_;
	out.col_stride_ = tmp;

	return (out);
}

// const matrix accessor insensitive to Transposed Matrice
const float&	matrix::at(size_t row, size_t col) const
{
	#ifdef DEBUG_MODE
		if (row >= n_rows_ || col >= n_cols_)
			throw std::runtime_error("matrix::at() const : DEBUG_MODE out of bounds");
	#endif

	return (addr_[row * row_stride_ + col * col_stride_]);
}

// non-const matrix accessor insensitive to Transposed Matrice
float& 			matrix::at(size_t row, size_t col)
{
	#ifdef DEBUG_MODE
		if (row >= n_rows_ || col >= n_cols_)
			throw std::runtime_error("matrix::at() : DEBUG_MODE out of bounds");
	#endif

	return (addr_[row * row_stride_ + col * col_stride_]);
}
