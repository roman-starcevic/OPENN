#include "matrix.hpp"

#include <cfloat>

/*
	strided matrix multiplication
	
	supports both row-major and column-major layouts
	thanks to the strided accessors

	shapes:
		src1	[M, K]
		src1	[K, N]
		out		[M, N]

	out[r,c] = sum(src1[r,i] * src2[i,c])

	products and accumulations are performed in fp64
	results are stored in fp32 with an overflow check in DEBUG_MODE

	the inner loop benefits from contiguous rows in src1 and contiguous columns in src2
*/
void	mat_mul(const matrix& src1, const matrix& src2, matrix& out)
{
	#ifdef DEBUG_MODE
		if (src1.empty() || src2.empty() || out.empty() || src1.get_col() != src2.get_row() || out.get_row() != src1.get_row() || out.get_col() != src2.get_col())
			throw std::runtime_error("mat_mul() DEBUG_MODE bad shape");
	#endif

	for (size_t c = 0; c < src2.get_col(); c++)
		for (size_t r = 0; r < src1.get_row(); r++)
		{
			double sum = 0.0;

			for (size_t i = 0; i < src1.get_col(); i++)
				sum += (double)src1.at(r, i) * src2.at(i, c);

			#ifdef DEBUG_MODE
				if (!(sum >= -FLT_MAX && sum <= FLT_MAX))
					throw std::runtime_error("mat_mul() DEBUG_MODE invalid FP32 result or overflow");
			#endif

			out.at(r, c) = (float)sum;
		}
}

/*
	in-place vector broadcastig

	the vector is added to every row of the matrix

	shapes:
		matrice	[M, N]
		vector	[1, N]

	mat[r, c] += vec[0, c]
*/
void	mat_add_row_vec(matrix& src_mat, const matrix& vec)
{
	#ifdef DEBUG_MODE
		if (src_mat.empty() || vec.empty() || vec.get_row() != 1 || vec.get_col() != src_mat.get_col())
			throw std::runtime_error("mat_add_row_vec() DEBUG_MODE bad shape");
	#endif

	const float	*v = vec.get_data();

	for (size_t r = 0; r < src_mat.get_row(); r++)
		for (size_t c = 0; c < src_mat.get_col(); c++)
			src_mat.at(r, c) += v[c];
}

/*
	in-place vector broadcastig

	the vector is added to every column of the matrix

	shapes:
		matrice	[M, N]
		vector	[M, 1]

	mat[r, c] += vec[r, 0]
*/
void	mat_add_col_vec(matrix& src_mat, const matrix& vec)
{
	#ifdef DEBUG_MODE
		if (src_mat.empty() || vec.empty() || vec.get_col() != 1 || vec.get_row() != src_mat.get_row())
			throw std::runtime_error("mat_add_col_vec() DEBUG_MODE bad shape");
	#endif

	const float	*v = vec.get_data();

	for (size_t c = 0; c < src_mat.get_col(); c++)
		for (size_t r = 0; r < src_mat.get_row(); r++)
			src_mat.at(r, c) += v[r];
}

/*
	row wise sum reduction

	shapes:
		src_mat	[M, N]
		dst_vec	[M, 1]
*/
void	mat_row_sum(const matrix& src_mat, matrix& dst_vec)
{
	#ifdef DEBUG_MODE
		if (src_mat.empty() || dst_vec.empty() || dst_vec.get_row() != src_mat.get_row() || dst_vec.get_col() != 1)
			throw std::runtime_error("mat_row_sum(): bad shape");
	#endif

	float	*v = dst_vec.get_data();

	for (size_t r = 0; r < src_mat.get_row(); r++)
	{
		double sum = 0.0;

		for (size_t c = 0; c < src_mat.get_col(); c++)
			sum += src_mat.at(r, c);

		#ifdef DEBUG_MODE
			if (!(sum >= -FLT_MAX && sum <= FLT_MAX))
				throw std::runtime_error("mat_row_sum() DEBUG_MODE invalid FP32 result or overflow");
		#endif

		v[r] = (float)sum;
	}
}

/*
	col wise sum reduction

	shapes:
		src_mat	[M, N]
		dst_vec	[1, N]
*/
void	mat_col_sum(const matrix& src_mat, matrix& dst_vec)
{
	#ifdef DEBUG_MODE
		if (src_mat.empty() || dst_vec.empty() || dst_vec.get_row() != 1 || dst_vec.get_col() != src_mat.get_col())
			throw std::runtime_error("mat_col_sum(): bad shape");
	#endif

	float	*v = dst_vec.get_data();

	for (size_t c = 0; c < src_mat.get_col(); c++)
	{
		double sum = 0.0;

		for (size_t r = 0; r < src_mat.get_row(); r++)
			sum += src_mat.at(r, c);

		#ifdef DEBUG_MODE
			if (!(sum >= -FLT_MAX && sum <= FLT_MAX))
				throw std::runtime_error("mat_col_sum() DEBUG_MODE invalid FP32 result or overflow");
		#endif

		v[c] = (float)sum;
	}
}
