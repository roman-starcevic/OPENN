#include "../initialization/initialization.hpp"

#include <cassert>
#include <cmath>

#ifdef NDEBUG
# error "Tests require assertions to be enabled"
#endif

static void test_distribution(const matrix& m, double expected_variance)
{
	const size_t	n = m.get_row() * m.get_col();
	const double	limit = std::sqrt(3.0 * expected_variance);

	double			sum = 0.0;
	double			sum_sq = 0.0;

	for (size_t r = 0; r < m.get_row(); r++)
	{
		for (size_t c = 0; c < m.get_col(); c++)
		{
			const double x = m.at(r, c);

			assert(std::fabs(x) <= limit + 1e-7);

			sum += x;
			sum_sq += x * x;
		}
	}

	const double	mean = sum / n;
	const double	variance = sum_sq / n - mean * mean;

	assert(std::fabs(mean) < 0.05 * std::sqrt(expected_variance));

	assert(std::fabs(variance - expected_variance) < 0.05 * expected_variance);
}

int main(void)
{
	float	memory[128 * 256];

	matrix	W(memory, 128, 256);
	rng		random(42, 54);

	init_he(W, random);
	test_distribution(W, 2.0 / 256);

	init_xavier(W, random);
	test_distribution(W, 2.0 / (128 + 256));

	init_lecun(W, random);
	test_distribution(W, 1.0 / 256);

	init_zero(W);

	for (size_t r = 0; r < W.get_row(); r++)
	{
		for (size_t c = 0; c < W.get_col(); c++)
			assert(W.at(r, c) == 0.0f);
	}

	return (0);
}