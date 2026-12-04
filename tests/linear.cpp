#include "../linear/linear.hpp"

#include <cassert>
#include <cmath>

#ifdef NDEBUG
# error "Tests require assertions to be enabled"
#endif

static void check_matrix(const matrix& m, const float* expected)
{
	for (size_t r = 0; r < m.get_row(); r++)
	{
		for (size_t c = 0; c < m.get_col(); c++)
		{
			const size_t i = r * m.get_col() + c;

			assert(std::fabs(m.at(r, c) - expected[i]) < 1e-6);
		}
	}
}

// dF / dZ = dZ
static double objective(const linear& layer, const matrix& X,
						const matrix& dZ, matrix& Z)
{
	layer.forward(X, Z);

	double	sum = 0.0;

	for (size_t r = 0; r < Z.get_row(); r++)
	{
		for (size_t c = 0; c < Z.get_col(); c++)
			sum += (double)Z.at(r, c) * dZ.at(r, c);
	}

	return (sum);
}

// dF / dx = (F(x + h) - F(x - h)) / (2 * h)
static void gradient_check(	matrix& parameter, const matrix& gradient, const linear& layer,
							const matrix& X, const matrix& dZ, matrix& Z)
{
	const float	h = 1.0f / 1024.0f;

	assert(parameter.get_row() == gradient.get_row());
	assert(parameter.get_col() == gradient.get_col());

	for (size_t r = 0; r < parameter.get_row(); r++)
	{
		for (size_t c = 0; c < parameter.get_col(); c++)
		{
			const float original = parameter.at(r, c);

			parameter.at(r, c) = original + h;
			const double positive = objective(layer, X, dZ, Z);

			parameter.at(r, c) = original - h;
			const double negative = objective(layer, X, dZ, Z);

			parameter.at(r, c) = original;

			const double numerical = (positive - negative) / (2.0 * h);

			const double analytical = gradient.at(r, c);

			assert(std::fabs(numerical - analytical) < 1e-3);
		}
	}
}

int main(void)
{
	float		x_data[] = {1, 2, 3,
							-1, 0, 2};

	float		w_data[] = {1, 0, -1,
							2, 1, 0};

	float		b_data[] = {0.5f, -1.0f};

	float		dz_data[] = {1, 2,
							 -1, 3};

	float		z_data[4];
	float		dw_data[6];
	float		db_data[2];
	float		dx_data[6];

	matrix		X(x_data, 2, 3);
	matrix		W(w_data, 2, 3);
	matrix		b(b_data, 1, 2);

	matrix		Z(z_data, 2, 2);
	matrix		dZ(dz_data, 2, 2);

	matrix		dW(dw_data, 2, 3);
	matrix		db(db_data, 1, 2);
	matrix		dX(dx_data, 2, 3);

	linear		layer(W, b);

	const float	expected_Z[] = {-1.5f, 3.0f,
								-2.5f, -3.0f};

	const float	expected_dW[] = {2, 2, 1,
								 -1, 4, 12};

	const float	expected_db[] = {0, 5};

	const float	expected_dX[] = {5, 2, -1,
								 5, 3, 1};

	// fwd
	layer.forward(X, Z);
	check_matrix(Z, expected_Z);

	// bwd
	layer.backward(X, dZ, dW, db, &dX);
	check_matrix(dW, expected_dW);
	check_matrix(db, expected_db);
	check_matrix(dX, expected_dX);

	// numerical gradient verification
	gradient_check(W, dW, layer, X, dZ, Z);
	gradient_check(b, db, layer, X, dZ, Z);
	gradient_check(X, dX, layer, X, dZ, Z);

	// backward without input gradient
	layer.backward(X, dZ, dW, db, NULL);

	check_matrix(dW, expected_dW);
	check_matrix(db, expected_db);
	check_matrix(dX, expected_dX);

	return (0);
}
