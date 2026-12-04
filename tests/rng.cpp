#include "../rng/rng.hpp"
#include <cassert>
#include <iostream>

int main(void)
{
	rng	random(42, 54);

	assert(random.gen_u32() == 0xa15c02b7u);
	assert(random.gen_u32() == 0x7b47f409u);
	assert(random.gen_u32() == 0xba1d3330u);
	assert(random.gen_u32() == 0x83d2f293u);
	assert(random.gen_u32() == 0xbfa4784bu);
	assert(random.gen_u32() == 0xcbed606eu);

	for (size_t i = 0; i < 10000; i++)
	{
		const double	x = random.uniform_real(-2.0, 5.0);

		assert(x >= -2.0 && x < 5.0);
	}

	return (0);
}