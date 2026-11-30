#include "../loss/loss.hpp"

#include <cassert>
#include <cmath>
#include <cstring>

#ifdef NDEBUG
# error "Tests require assertions to be enabled"
#endif

#ifdef DEBUG_MODE
static void	test_invalid(matrix& z, matrix& dz, const uint8_t *labels)
{
	try
	{
		loss(z, dz, labels);
		assert(false);
	}
	catch (const std::runtime_error&)
	{	}
}
#endif

int	main(void)
{
	const float		input[] = {0, (float)std::log(2.0), (float)std::log(4.0), 1000, -1000, -1000};

	const uint8_t	labels[] = {1, 2};
	const float		expected_p[] = {1.f/7, 2.f/7, 4.f/7, 1, 0, 0};
	const float		expected_dz[] = {1.f/14, -5.f/14, 2.f/7, .5f, 0, -.5f};

	// eps for epsilon is the acceptable error tolerance
	const double	eps = 1e-6; // 10^-6 // 0.000001

	// used as h (step) in central finite dif computation
	const float		h = 1.f / 1024;

	float			data[6], grad[6], scratch[6];

	matrix			z(data, 2, 3);
	matrix			dz(grad, 2, 3);
	matrix			tmp(scratch, 2, 3);

	// correctness and stability
	// stability because assert(inf < eps) will fail
	// the correctness is ensured by epsilon wich allow a little tolerance
	std::memcpy(data, input, sizeof(data));

	const double	L = loss(z, dz, labels);

	assert(std::fabs(L - (std::log(3.5) + 2000.0) / 2) < eps);

	for (size_t i = 0; i < 6; i++)
	{
		assert(std::fabs(data[i] - expected_p[i]) < eps);
		assert(std::fabs(grad[i] - expected_dz[i]) < eps);
	}

	// gradient check using central finite differences
	for (size_t i = 0; i < 6; i++)
	{
		// compute loss with a positive perturbation
		// aka forward
		std::memcpy(data, input, sizeof(data));
		data[i] += h;
		const double	plus = loss(z, tmp, labels);

		// compute loss with a negative perturbation
		// aka backward
		std::memcpy(data, input, sizeof(data));
		data[i] -= h;
		const double	minus = loss(z, tmp, labels);

		// compute aproximative derivative
		// central finite difference = (f(x + h) - f(x - h)) / 2h
		const double	numerical = (plus - minus) / (2 * h);

		// check error tolerance between both results
		assert(std::fabs(numerical - grad[i]) < eps);
	}

	// check shapes
	#ifdef DEBUG_MODE
		matrix			empty;
		matrix			wrong(scratch, 3, 2);
		const uint8_t	invalid[] = {3, 2};

		test_invalid(empty, dz, labels);
		test_invalid(z, wrong, labels);
		test_invalid(z, dz, NULL);
		test_invalid(z, dz, invalid);
	#endif

	return (0);
}