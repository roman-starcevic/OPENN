#pragma once

#include <stdexcept>
#include <cfloat>

#include <time.h>
#include <stddef.h>
#include <stdint.h>

#include "../matrix/matrix.hpp"

struct s_metrics
{
	size_t	n_samples;
	size_t	n_correct;
	double	loss; // loss is the avg per sample
	double	elapsed_seconds;

	double	accuracy(void)				const	{	return (n_samples ? (double)n_correct / n_samples : 0.0);	}
	double	samples_per_second(void)	const	{	return (elapsed_seconds > 0.0 ? n_samples / elapsed_seconds : 0.0);	}
};

s_metrics	merge_metrics(const s_metrics& a, const s_metrics& b);
size_t		argmax(const matrix& m, size_t row_id);
size_t		count_correct(const matrix& m, const uint8_t *labels);
double		metrics_now(void);
