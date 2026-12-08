#include "../dataset/dataset.hpp"
#include "idx_fixture.hpp"
#include <iostream>

static void	test_read_batch(const idx_fixture& files, bool transpose)
{
	const s_dataset_opt	opt = {5, 1, transpose};
	const dataset		data(files.images(), files.labels(), opt);

	assert(data.count() == 5 && data.input_size() == 784 && data.n_classes() == 5);
	assert(data.img_addr(4)[783] == 21 && *data.label_addr(4) == 5);

	// Non-sequential indices, including a repeated image.
	const size_t		indices[] = {4, 0, 4};
	float				pixels[3 * 784];
	uint8_t				labels[3];

	for (size_t i = 0; i < 3 * 784; ++i)
		pixels[i] = -1.0f;

	matrix				X(pixels, 3, 784);

	data.read_batch(indices, X, labels);

	for (size_t r = 0; r < 3; ++r)
	{
		assert(labels[r] == indices[r]);
		for (size_t j = 0; j < 784; ++j)
		{
			const size_t	src = transpose ? (j % 28) * 28 + j / 28 : j;
			check_pixel(X.at(r, j), idx_fixture::pixel(indices[r], src));
		}
	}
}

static void	test_invalid_batch(const idx_fixture& files)
{
	const s_dataset_opt	opt = {5, 1, false};
	const dataset		data(files.images(), files.labels(), opt);
	const size_t		indices[] = {0, 5};
	float				pixels[2 * 784];
	uint8_t				labels[] = {255, 255};

	for (size_t i = 0; i < 2 * 784; ++i)
		pixels[i] = -1.0f;

	matrix				X(pixels, 2, 784), wrong(pixels, 2, 783);

	try
	{
		data.read_batch(indices, X, labels);
		assert(false);
	}
	catch (const std::out_of_range&)
	{	}

	// Reject the whole batch before writing any sample.
	for (size_t i = 0; i < 2 * 784; ++i)
		assert(pixels[i] == -1.0f);

	assert(labels[0] == 255 && labels[1] == 255);

	const size_t		valid[] = {0, 1};

	try
	{
		data.read_batch(valid, wrong, labels);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}

	try
	{
		data.read_batch(NULL, X, labels);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}

	try
	{
		data.read_batch(valid, X, NULL);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}
}

static void	test_invalid_files(idx_fixture& files)
{
	const s_dataset_opt			opt = {5, 1, false};
	const idx_fixture::defect	faults[] = {
		idx_fixture::BAD_IMAGE_MAGIC, idx_fixture::BAD_LABEL_MAGIC,
		idx_fixture::BAD_COUNT, idx_fixture::BAD_DIMENSIONS,
		idx_fixture::SHORT_HEADER, idx_fixture::SHORT_IMAGE,
		idx_fixture::SHORT_LABEL, idx_fixture::EXTRA_IMAGE_BYTE,
		idx_fixture::EXTRA_LABEL_BYTE, idx_fixture::LABEL_TOO_LOW,
		idx_fixture::LABEL_TOO_HIGH};

	for (size_t i = 0; i < sizeof(faults) / sizeof(faults[0]); ++i)
	{
		files.write(faults[i]);
		try
		{
			dataset data(files.images(), files.labels(), opt);
			assert(false);
		}
		catch (const std::runtime_error&)
		{	}
	}

	files.write(idx_fixture::VALID);

	const s_dataset_opt invalid[] = {{0, 0, false}, {2, 255, false}};

	for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i)
	{
		try
		{
			dataset data(files.images(), files.labels(), invalid[i]);
			assert(false);
		}
		catch (const std::invalid_argument&)
		{	}
	}
}

int main()
{
	idx_fixture	files;
	test_read_batch(files, false);
	test_read_batch(files, true);
	test_invalid_batch(files);
	test_invalid_files(files);
	return (0);
}
