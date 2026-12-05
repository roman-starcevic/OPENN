#include "../rng/rng.hpp"

#include <stddef.h>
#include <cassert>

#ifdef NDEBUG
# error "Tests require assertions to be enabled"
#endif

static void	test_reference(void)
{
	rng	random(42, 54);

	assert(random.gen_u32() == 0xa15c02b7u);
	assert(random.gen_u32() == 0x7b47f409u);
	assert(random.gen_u32() == 0xba1d3330u);
	assert(random.gen_u32() == 0x83d2f293u);
	assert(random.gen_u32() == 0xbfa4784bu);
	assert(random.gen_u32() == 0xcbed606eu);
}

static void	test_reproducibility(void)
{
	rng	a(42, 54);
	rng	b(42, 54);

	for (size_t i = 0; i < 1000; i++)
		assert(a.gen_u32() == b.gen_u32());
}

static void	test_seed(void)
{
	rng		a(42, 54);
	rng		b(43, 54);

	bool	different = false;

	for (size_t i = 0; i < 1000; i++)
	{
		if (a.gen_u32() != b.gen_u32())
			different = true;
	}

	assert(different);
}

static void	test_uniform_real(void)
{
	rng	random(42, 54);

	for (size_t i = 0; i < 10000; i++)
	{
		double	a = random.uniform_real(-1.0, 1.0);
		double	b = random.uniform_real(10.0, 20.0);
		double	c = random.uniform_real(-20.0, -10.0);

		assert(a >= -1.0 && a < 1.0);
		assert(b >= 10.0 && b < 20.0);
		assert(c >= -20.0 && c < -10.0);
	}
}

int	main(void)
{
	test_reference();
	test_reproducibility();
	test_seed();
	test_uniform_real();

	return (0);
}
