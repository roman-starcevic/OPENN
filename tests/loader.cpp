#include "../loader/loader.hpp"
#include "../activation/activation.hpp"
#include "idx_fixture.hpp"
#include <iostream>

// Check sample identity, order, active batch and cursor at each step.
static void	check_epoch(loader& data, workspace& ws, const size_t* order, size_t count)
{
	size_t	cursor = 0;

	while (cursor < count)
	{
		assert(data.has_next() && data.remaining() == count - cursor);

		const size_t	left = count - cursor;
		const size_t	expected = left < ws.max_batch() ? left : ws.max_batch();
		const size_t	n = data.next(ws);

		assert(n == expected && ws.batch() == expected);

		const matrix	X = ws.A(0);

		assert(X.get_row() == expected && X.get_col() == 784);

		for (size_t r = 0; r < n; ++r)
		{
			const size_t i = order[cursor + r];
			assert(ws.labels()[r] == i);
			check_pixel(X.at(r, 0), (uint8_t)(20 * i));
			check_pixel(X.at(r, 783), (uint8_t)(17 + i));
		}
		cursor += n;
	}

	assert(!data.has_next() && data.remaining() == 0);

	try
	{
		data.next(ws);
		assert(false);
	}
	catch (const std::out_of_range&)
	{	}
}

static void	test_iteration(const dataset& ds, workspace& ws)
{
	size_t			order[] = {4, 1, 3, 0, 2};
	const size_t	expected[] = {4, 1, 3, 0, 2};
	loader			data(ds, order, 5);

	check_epoch(data, ws, expected, 5); // batches: 2, 2, 1
	data.reset();
	check_epoch(data, ws, expected, 5); // grows active batch back to 2

	data.reset();
	data.next(ws);

	rng				random(42, 55);

	try {
		data.shuffle(random);
		assert(false);
	}
	catch (const std::logic_error&)
	{	}

	assert(data.remaining() == 3);
}

static void	test_shuffle(const dataset& ds, workspace& ws)
{
	size_t			a[] = {4, 1, 3, 0, 2};
	size_t			b[] = {4, 1, 3, 0, 2};
	const size_t	canonical[] = {4, 1, 3, 0, 2};
	size_t			shuffled[5];
	loader			first(ds, a, 5), second(ds, b, 5);
	rng				ra(42, 55), rb(42, 55);
	
	first.shuffle(ra);
	second.shuffle(rb);

	bool			seen[5] = {}, changed = false;
	
	for (size_t i = 0; i < 5; ++i)
	{
		assert(a[i] < 5 && !seen[a[i]]);
		seen[a[i]] = true;
		assert(a[i] == b[i]);
		changed = changed || a[i] != canonical[i];
		shuffled[i] = a[i];
	}

	assert(changed); // Fixed seed chosen to produce a non-identity permutation.

	check_epoch(first, ws, shuffled, 5);
	first.reset();
	check_epoch(first, ws, shuffled, 5); // reset must not undo the shuffle
	first.restore_order();
	check_epoch(first, ws, canonical, 5);

	for (size_t i = 0; i < 5; ++i)
		assert(a[i] == canonical[i]);
}

static void	test_owned_ranges(const dataset& ds, workspace& ws)
{
	const size_t			all[] = {0, 1, 2, 3, 4};
	loader					full(ds);

	check_epoch(full, ws, all, 5);

	const s_sample_range	range = {1, 3};
	const size_t			expected[] = {1, 2, 3};
	loader					part(ds, range);
	rng						random(42, 55);

	part.shuffle(random);
	part.restore_order();

	check_epoch(part, ws, expected, 3);

	const s_sample_range	invalid = {4, 2};

	try
	{
		loader bad(ds, invalid);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}
}

static void	test_invalid_calls(const dataset& ds)
{
	size_t		bad[] = {0, 5};
	try
	{
		loader	data(ds, bad, 2);
		assert(false);
	}
	catch (const std::out_of_range&)
	{	}

	size_t 		good[] = {0, 1};
	try
	{
		loader	data(ds, good, 0);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}

	try
	{
		loader	data(ds, NULL, 2);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}

	loader				data(ds, good, 2);
	const s_model_spec	bad_input = {783, 5, 1, {{4, ACT_RELU}}};
	const s_model_spec	bad_output = {784, 4, 1, {{4, ACT_RELU}}};
	workspace			wrong_input(bad_input, 2, false);
	workspace			wrong_output(bad_output, 2, false);

	try
	{
		data.next(wrong_input);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}

	try
	{
		data.next(wrong_output);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}

	assert(data.remaining() == 2);
}

int main()
{
	idx_fixture			files;
	const s_dataset_opt	opt = {5, 1, false};
	const dataset		ds(files.images(), files.labels(), opt);
	const s_model_spec	spec = {784, 5, 1, {{4, ACT_RELU}}};
	workspace			ws(spec, 2, false);
	
	test_iteration(ds, ws);
	test_shuffle(ds, ws);
	test_owned_ranges(ds, ws);
	test_invalid_calls(ds);
	
	return (0);
}
