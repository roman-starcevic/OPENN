#include "../rng/rng.hpp"

#include <cassert>
#include <stdexcept>

#ifdef NDEBUG
# error "Tests require assertions to be enabled"
#endif

static void	test_bounds(void)
{
	rng	random(42, 54);

	const uint32_t	bounds[] = {
		1, 2, 3, 10, 100,
		0x80000001u,
		UINT32_MAX
	};

	for (size_t i = 0; i < sizeof(bounds) / sizeof(bounds[0]); i++)
	{
		for (size_t j = 0; j < 10000; j++)
			assert(random.uniform_u32(bounds[i]) < bounds[i]);
	}
}

static void	test_reproducibility(void)
{
	rng	a(42, 54);
	rng	b(42, 54);

	for (size_t i = 0; i < 10000; i++)
		assert(a.uniform_u32(60000) == b.uniform_u32(60000));
}

static void	test_distribution(void)
{
	rng		random(42, 54);
	size_t	counts[10] = {};

	for (size_t i = 0; i < 100000; i++)
		counts[random.uniform_u32(10)]++;

	for (size_t i = 0; i < 10; i++)
	{
		assert(counts[i] > 9500);
		assert(counts[i] < 10500);
	}
}

static void	test_rejection(void)
{
	rng				random(42, 54);
	rng				reference(42, 54);

	const uint32_t	bound = 0x80000001u;

	for (size_t i = 0; i < 100; i++)
	{
		uint32_t	value;

		do
			value = reference.gen_u32();
		while (value < 0x7fffffffu);

		assert(random.uniform_u32(bound) == value % bound);
	}
}

int	main(void)
{
	test_bounds();
	test_reproducibility();
	test_distribution();
	test_rejection();

	rng	random(42, 54);

	try
	{
		random.uniform_u32(0);
		assert(false);
	}
	catch (const std::logic_error&)
	{	}

	return (0);
}
