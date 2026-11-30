#pragma once

#include <stdint.h>
#include <stdlib.h>

#define MAX_SIDE_SIZE	4096
#define MAX_ROWS		MAX_SIDE_SIZE
#define MAX_COLS		MAX_SIDE_SIZE

#ifdef DEBUG_MODE
# include <stdexcept>
#endif

/*
	non-owning strided matrix

	note:
	- the caller is responsible for the memory lifetime
	- copies and transpositions share same memory
	- input validation is enabled only with : #ifdef DEBUG_MODE
*/
class matrix
{
	private:
		float		*addr_;			// 8B
		uint16_t	n_rows_;		// 2B
		uint16_t	n_cols_;		// 2B
		uint16_t	row_stride_;	// 2B
		uint16_t	col_stride_;	// 2B
									// TOTAL 16 Bytes on x86-64

	public:
		matrix(void);
		matrix(float *memory, size_t n_rows, size_t n_cols);

		// Zero-copy transposition just swap strides and dimensions
		matrix			transpose(void)	const;

		// matrix accessors
		float& 			at(size_t row, size_t col);
		const float&	at(size_t row, size_t col)	const;

		/* Getters */
		uint16_t		get_row(void)	const
		{	return (n_rows_);	}

		uint16_t		get_col(void)	const
		{	return (n_cols_);	}

		const float		*get_data(void)	const
		{	return (addr_);	}

		float			*get_data(void)
		{	return (addr_);	}

		/* Tools */
		bool			contiguous_rows(void)	const
		{	return (col_stride_ == 1 && row_stride_ == n_cols_);	}

		bool			contiguous_cols(void)	const
		{	return (row_stride_ == 1 && col_stride_ == n_rows_);	}

		bool			empty(void)					const
		{	return (!n_rows_ && !n_cols_);	}

		size_t			size_floats(void)			const
		{	return ((size_t)n_rows_ * n_cols_);	}

		size_t			size_bytes(void)			const
		{	return (size_floats() * sizeof(float));	}
};

/* memory */
void	mat_copy(matrix& dst, const matrix& src);

/* operations */
void	mat_mul(const matrix& a, const matrix& b, matrix& out);
void	mat_add_row_vec(matrix& src_mat, const matrix& vec);
void	mat_add_col_vec(matrix& src_mat, const matrix& vec);
void	mat_row_sum(const matrix& src_mat, matrix& dst_vec);
void	mat_col_sum(const matrix& src_mat, matrix& dst_vec);

// void mat_sgd_update(mat grad, mat output, float learning rate)