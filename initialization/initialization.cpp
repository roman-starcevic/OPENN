#include "initialization.hpp"

static void	init_uniform(matrix& m, rng& random, float limit)
{
	for (size_t r = 0; r < m.get_row(); r++)
	{
		for (size_t c = 0; c < m.get_col(); c++)
			m.at(r, c) = random.uniform_real(-limit, limit);
	}
}

void	init_he(matrix& m, rng& random)
{
	float limit = std::sqrt(6.0f / m.get_col());
	init_uniform(m, random, limit);
}

void	init_xavier(matrix& m, rng& random)
{
	float limit = std::sqrt(6.0f / (m.get_col() + m.get_row()));
	init_uniform(m, random, limit);
}

void	init_lecun(matrix& m, rng& random)
{
	float limit = std::sqrt(3.0f / m.get_col());
	init_uniform(m, random, limit);
}

void	init_zero(matrix& m)
{
	for (size_t r = 0; r < m.get_row(); r++)
	{
		for (size_t c = 0; c < m.get_col(); c++)
			m.at(r, c) = 0.0f;
	}
}
