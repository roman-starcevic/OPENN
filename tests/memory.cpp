#include "../memory/memory.hpp"
#include "../activation/activation.hpp"

#include <cassert>
#include <stdexcept>

#ifdef NDEBUG
# error "Tests require assertions to be enabled"
#endif

static void check_region(const s_mem_region& region, size_t offset, size_t rows, size_t cols)
{
	assert(region.offset == offset);
	assert(region.rows == rows);
	assert(region.cols == cols);
	assert(region.offset % MEM_ALIGNMENT == 0);
}

static void test_alignment(void)
{
	assert(align_up(0) == 0);
	assert(align_up(1) == 64);
	assert(align_up(63) == 64);
	assert(align_up(64) == 64);
	assert(align_up(65) == 128);
	assert(align_up(127) == 128);
	assert(align_up(128) == 128);
}

static void test_mem_region(void)
{
	size_t			cursor = 0;
	s_mem_region	W;
	s_mem_region	b;

	reserve_mem_region(cursor, W, 5, 3);

	check_region(W, 0, 5, 3);
	assert(cursor == 60);

	reserve_mem_region(cursor, b, 1, 5);

	check_region(b, 64, 1, 5);
	assert(cursor == 84);

	reserve_mem_region(cursor, W, 2, 5);

	check_region(W, 128, 2, 5);
	assert(cursor == 168);
}

static void test_hidden_layer(void)
{
	// layers: 3 ; 5 ; 2

	const s_model_spec	spec = {3, 2, 1, {{5, ACT_RELU}}};

	const s_parameters_layout layout = compute_parameters_layout(spec);

	assert(layout.n_layer == 2);
	assert(layout.byte_size == 200);

	check_region(layout.layers[0].W, 0,   5, 3);
	check_region(layout.layers[0].b, 64,  1, 5);

	check_region(layout.layers[1].W, 128, 2, 5);
	check_region(layout.layers[1].b, 192, 1, 2);
}

static void test_no_hidden_layer(void)
{
	// layers: 3 ; 2

	const s_model_spec spec = { 3, 2, 0, {}};

	const s_parameters_layout layout = compute_parameters_layout(spec);

	assert(layout.n_layer == 1);
	assert(layout.byte_size == 72);

	check_region(layout.layers[0].W, 0,  2, 3);
	check_region(layout.layers[0].b, 64, 1, 2);
}

static void test_multiple_hidden_layers(void)
{
	// layers: 784 ; 128 ; 64 ; 10

	const s_model_spec	spec = {784, 10, 2, {{128, ACT_RELU}, {64, ACT_SIGMOID}}};

	const s_parameters_layout layout = compute_parameters_layout(spec);

	assert(layout.n_layer == 3);
	assert(layout.byte_size == 437544);

	check_region(layout.layers[0].W, 0,			128,	784);
	check_region(layout.layers[0].b, 401408,	1,		128);

	check_region(layout.layers[1].W, 401920,	64,		128);
	check_region(layout.layers[1].b, 434688,	1,		64);

	check_region(layout.layers[2].W, 434944,	10,		64);
	check_region(layout.layers[2].b, 437504,	1,		10);
}

static void test_invalid_shape(void)
{
	size_t          cursor = 0;
	s_mem_region    region = {};

	try
	{
		reserve_mem_region(cursor, region, 0, 16);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}

	try
	{
		reserve_mem_region(cursor, region, MAX_ROWS + 1, 16);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}

	assert(cursor == 0);
	check_region(region, 0, 0, 0);
}

static void test_overflow(void)
{
	size_t          cursor = SIZE_MAX;
	s_mem_region    region = {};

	// overflow during alignment
	try
	{
		reserve_mem_region(cursor, region, 1, 1);
		assert(false);
	}
	catch (const std::overflow_error&)
	{	}

	assert(cursor == SIZE_MAX);

	// limit size_t test
	cursor = static_cast<size_t>(UINT32_MAX) - 63;

	const size_t previous = cursor;

	try
	{
		reserve_mem_region(cursor, region, 1, 16);
		assert(false);
	}
	catch (const std::overflow_error&)
	{	}

	assert(cursor == previous);
	check_region(region, 0, 0, 0);
}

static void test_invalid_spec(void)
{
	s_model_spec spec = {};

	try
	{
		compute_parameters_layout(spec);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}
}

int main(void)
{
	assert(sizeof(float) == 4);

	test_alignment();
	test_mem_region();

	test_hidden_layer();
	test_no_hidden_layer();
	test_multiple_hidden_layers();

	test_invalid_shape();
	test_overflow();
	test_invalid_spec();

	return (0);
}
