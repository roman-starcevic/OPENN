#pragma once

#include "../matrix/matrix.hpp"

#include <stdint.h>
#include <cmath>

double  loss(matrix& logits, matrix& dZf, const uint8_t *labels);
