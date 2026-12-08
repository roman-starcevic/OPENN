#include "metrics.hpp"

s_metrics	merge_metrics(const s_metrics& a, const s_metrics& b)
{
	if (a.n_correct > a.n_samples || b.n_correct > b.n_samples || a.n_samples > SIZE_MAX - b.n_samples)
		throw std::invalid_argument("merge_metrics: invalid sample counts");

	s_metrics	out	= {};

	out.n_samples = a.n_samples + b.n_samples;
	out.n_correct = a.n_correct + b.n_correct;
	out.elapsed_seconds = a.elapsed_seconds + b.elapsed_seconds;

	if (out.n_samples)
		out.loss = (a.loss * ((double)a.n_samples / out.n_samples)) + (b.loss * ((double)b.n_samples / out.n_samples));

	return (out);
}

/*
	the final logits are a row so we do the argmax row wise
*/
size_t		argmax(const matrix& m, size_t row_id)
{
	if (m.empty() || row_id >= m.get_row())
		throw std::invalid_argument("argmax: invalid matrice shape or row_id");
	
	size_t	best = 0;
	float	best_value = m.at(row_id, 0);

	for (size_t c = 1; c < m.get_col(); c++)
	{
		if (m.at(row_id, c) > best_value)
		{
			best = c;
			best_value = m.at(row_id, c);
		}
	}

	return (best);
}

/*
	the final logits are a row so we do the argmax row wise, to get all the final predications
*/
size_t		count_correct(const matrix& m, const uint8_t *labels)
{
	if (!labels || m.empty())
		throw std::invalid_argument("count_correct: invalid matrice or labels shape");

	size_t	correct = 0;

	for (size_t r = 0; r < m.get_row(); r++)
		correct += (argmax(m, r) == labels[r]);

	return (correct);
}

double		metrics_now(void)
{
	struct timespec	ts;
	
	if (clock_gettime(CLOCK_MONOTONIC, &ts))
		throw std::runtime_error("metrics: clock_gettime() failed");
	
	return ((double)ts.tv_sec + (double)ts.tv_nsec * 1e-9);
}
