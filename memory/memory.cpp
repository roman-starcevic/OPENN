#include "memory.hpp"

void				reserve_mem_region(size_t& cursor, s_mem_region& region, size_t rows, size_t cols)
{
	if (!rows || rows > MAX_ROWS || !cols || cols > MAX_COLS)
		throw std::invalid_argument("reserve_mem_region: invalid shape");

	if (rows > SIZE_MAX / cols || rows * cols > SIZE_MAX / sizeof(float) || cursor > SIZE_MAX - (MEM_ALIGNMENT - 1))
		throw std::overflow_error("reserve_mem_region: overflow");
	
	size_t	start = align_up(cursor);
	size_t	bytes = rows * cols * sizeof(float);

	if (bytes > SIZE_MAX - start || start > UINT32_MAX || start + bytes > UINT32_MAX)
		throw std::overflow_error("reserve_mem_region: overflow");

	region.offset = (uint32_t)start;
	region.rows = (uint16_t)rows;
	region.cols = (uint16_t)cols;

	cursor = start + bytes;
}

s_parameters_layout	compute_parameters_layout(const s_model_spec& spec)
{
	if (!valid_spec(spec))
		throw std::invalid_argument("invalid model specification");

	s_parameters_layout	layout;
	size_t				cursor = 0;
	size_t				in = spec.input_size;
	size_t				out;

	layout.n_layer = spec.n_hidden + 1;

	// traverse until last layer to treat last layer out of an additional condition
	for (size_t	i = 0; i < layout.n_layer - 1; i++)
	{
		out = spec.hidden[i].neurons;

		reserve_mem_region(cursor, layout.layers[i].W, out, in);
		reserve_mem_region(cursor, layout.layers[i].b, 1, out);

		in = out;
	}

	// treat last layer independantly
	out = spec.output_size;

	reserve_mem_region(cursor, layout.layers[layout.n_layer - 1].W, out, in);
	reserve_mem_region(cursor, layout.layers[layout.n_layer - 1].b, 1, out);

	layout.byte_size = cursor;

	return (layout);
}