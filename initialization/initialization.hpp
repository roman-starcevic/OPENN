#pragma once

#include <cmath>

#include "../rng/rng.hpp"
#include "../matrix/matrix.hpp"

// MODE_AUTO will be usefull when the user dont specify the init mode
// the approriate init will be choosed for the corresonding activation func()
// eg. sigmoid is good with xavier init
enum e_init_func
{
	INIT_AUTO,
	INIT_HE,
	INIT_XAVIER,
	INIT_LECUN,
	INIT_ZERO
};

void	init_zero(matrix& m);
void	init_he(matrix& W, rng& random);
void	init_xavier(matrix& W, rng& random);
void	init_lecun(matrix& W, rng& random);
