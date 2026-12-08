#include "../metrics/metrics.hpp"
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <iostream>

#ifdef NDEBUG
# error "Tests require assertions"
#endif

static void	test_aggregation()
{
	const s_metrics	a = {2, 1, 2.0, 0.25};
	const s_metrics	b = {3, 3, 5.0, 0.75};
	const s_metrics	m = merge_metrics(a, b);

	assert(m.n_samples == 5 && m.n_correct == 4);
	assert(std::fabs(m.loss - 3.8) < 1e-12);
	assert(m.elapsed_seconds == 1.0);
	assert(std::fabs(m.accuracy() - 0.8) < 1e-12);
	assert(m.samples_per_second() == 5.0);

	const s_metrics	empty = {};

	assert(empty.accuracy() == 0 && empty.samples_per_second() == 0);

	const s_metrics	zero = merge_metrics(empty, empty);

	assert(zero.n_samples == 0 && zero.n_correct == 0);
	assert(zero.loss == 0.0 && zero.elapsed_seconds == 0.0);

	const s_metrics	identity = merge_metrics(empty, m);

	assert(identity.n_samples == m.n_samples && identity.n_correct == m.n_correct);
	assert(identity.loss == m.loss && identity.elapsed_seconds == m.elapsed_seconds);
	
	const s_metrics	invalid = {1, 2, 0, 0};
	const s_metrics	overflow = {SIZE_MAX, 0, 0, 0};

	try
	{
		merge_metrics(a, invalid);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}

	try
	{
		merge_metrics(a, overflow);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}
}

static void test_classification()
{
	float			raw[] = {-4,-2,-3, 5,5,1, -3,-4,-1};
	float			transposed[] = {-4,5,-3, -2,5,-4, -3,1,-1};
	const matrix	logits(raw, 3, 3), t(transposed, 3, 3);
	const uint8_t	labels[] = {1, 1, 2};
	const size_t	expected[] = {1, 0, 2};

	for (size_t r = 0; r < 3; ++r)
	{
		assert(argmax(logits,r) == expected[r]);
		assert(argmax(t.transpose(),r) == expected[r]);
	}

	assert(count_correct(logits, labels) == 2);
	assert(count_correct(t.transpose(), labels) == 2);

	try
	{
		count_correct(logits, NULL);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}

	try
	{
		argmax(logits, 3);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}
}

int main()
{
	test_aggregation();
	test_classification();
}
