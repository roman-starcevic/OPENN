#include "../mlp/mlp.hpp"
#include "../loss/loss.hpp"

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <string>
#include <stdexcept>
#include <unistd.h>

#ifdef NDEBUG
# error "Tests require assertions to be enabled"
#endif

/*
	Helpers
*/

static matrix	weight(minitensor& mt, size_t i)
{
	const s_mem_region& r = mt.layout().layers[i].W;

	return (matrix(
		(float*)(mt.data_ui8() + r.offset),
		r.rows, r.cols
	));
}

static matrix	bias(minitensor& mt, size_t i)
{
	const s_mem_region& r = mt.layout().layers[i].b;

	return (matrix(
		(float*)(mt.data_ui8() + r.offset),
		r.rows, r.cols
	));
}

static void	fill(matrix m, const float *values)
{
	for (size_t r = 0; r < m.get_row(); r++)
		for (size_t c = 0; c < m.get_col(); c++)
			m.at(r, c) = values[r * m.get_col() + c];
}

static void	check(const matrix& m, const float *expected)
{
	for (size_t r = 0; r < m.get_row(); r++)
	{
		for (size_t c = 0; c < m.get_col(); c++)
		{
			assert(std::fabs(
				m.at(r, c) - expected[r * m.get_col() + c]
			) < 1e-6);
		}
	}
}

/*
	Exact forward, backward and SGD test.

	Architecture: 2 -> 2 (ReLU) -> 2
	Batch size: 2
*/

static void	test_execution(const char *path)
{
	const s_model_spec spec = {
		2, 2, 1, {{2, ACT_RELU}}
	};

	create_minitensor(path, spec);

	minitensor	params(path);
	workspace	ws(spec, 2, true);
	mlp			nn(params, ws);

	const float W0[] = {1, -1, -1, 1};
	const float W1[] = {1, 2, -1, 1};
	const float X[] = {2, 1, 1, 3};

	fill(weight(params, 0), W0);
	fill(weight(params, 1), W1);
	fill(ws.A(0), X);

	// Forward

	const float A1[] = {1, 0, 0, 2};
	const float logits[] = {1, -1, 4, 2};

	check(nn.forward(), logits);
	check(ws.A(1), A1);

	// Manually initialize output gradient.

	const float dZ1[] = {1, -1, 2, 1};

	fill(ws.dZ(1), dZ1);

	nn.backward();

	const float dZ0[] = {2, 0, 0, 5};
	const float dW0[] = {4, 2, 5, 15};
	const float db0[] = {2, 5};
	const float dW1[] = {1, 4, -1, 2};
	const float db1[] = {3, 0};

	check(ws.dZ(0), dZ0);
	check(ws.dZ(1), dZ1);

	check(ws.dW(0), dW0);
	check(ws.db(0), db0);

	check(ws.dW(1), dW1);
	check(ws.db(1), db1);

	// Backward must not modify parameters.

	const float zero[] = {0, 0};

	check(weight(params, 0), W0);
	check(weight(params, 1), W1);
	check(bias(params, 0), zero);
	check(bias(params, 1), zero);

	// SGD

	nn.sgd(0.125f);

	const float new_W0[] = {
		0.5f, -1.25f,
		-1.625f, -0.875f
	};

	const float new_W1[] = {
		0.875f, 1.5f,
		-0.875f, 0.75f
	};

	const float new_b0[] = {-0.25f, -0.625f};
	const float new_b1[] = {-0.375f, 0.0f};

	check(weight(params, 0), new_W0);
	check(weight(params, 1), new_W1);
	check(bias(params, 0), new_b0);
	check(bias(params, 1), new_b1);
}

/*
	Automatic initialization and reproducibility.
*/

static void	test_initialization(const char *path)
{
	const s_model_spec spec = {
		2, 2, 4,
		{
			{2, ACT_RELU},
			{2, ACT_LEAKY_RELU},
			{2, ACT_SIGMOID},
			{2, ACT_TANH}
		}
	};

	create_minitensor(path, spec);

	minitensor	params(path);
	workspace	ws(spec, 1, true);
	mlp			nn(params, ws);

	const e_init_func methods[] = {
		INIT_AUTO,
		INIT_AUTO,
		INIT_AUTO,
		INIT_AUTO,
		INIT_AUTO
	};

	nn.initialize(methods, 5, 42, 54);

	// Compare automatic initialization against direct calls
	// to the corresponding initialization functions.

	for (size_t pass = 0; pass < 2; pass++)
	{
		rng random(42, 54);

		nn.initialize(methods, 5, 42, 54);

		for (size_t i = 0; i < 5; i++)
		{
			float memory[4];
			matrix expected(memory, 2, 2);

			if (i < 2)
				init_he(expected, random);
			else
				init_xavier(expected, random);

			check(weight(params, i), memory);

			const float zero[] = {0, 0};

			check(bias(params, i), zero);
		}
	}

	// Explicit choices must override automatic initialization.

	const e_init_func explicit_methods[] = {
		INIT_ZERO,
		INIT_AUTO,
		INIT_AUTO,
		INIT_AUTO,
		INIT_ZERO
	};

	nn.initialize(explicit_methods, 5, 42, 54);

	const float zero[] = {0, 0, 0, 0};

	check(weight(params, 0), zero);
	check(weight(params, 4), zero);

	// Reject incorrect initialization count.

	try
	{
		nn.initialize(methods, 4, 42, 54);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}
}

/*
	Minimum and maximum supported layer count.
	Inference workspace must reject training operations.
*/

static void	test_layer_limits(const char *path, size_t hidden)
{
	s_model_spec spec = {};

	spec.input_size = 2;
	spec.output_size = 2;
	spec.n_hidden = hidden;

	for (size_t i = 0; i < hidden; i++)
	{
		spec.hidden[i].neurons = 2;
		spec.hidden[i].activation_id = ACT_RELU;
	}

	create_minitensor(path, spec);

	minitensor	params(path);
	workspace	ws(spec, 1, false);
	mlp			nn(params, ws);

	assert(params.n_layers() == hidden + 1);

	const float X[] = {1, 2};
	const float expected[] = {0, 0};

	fill(ws.A(0), X);

	check(nn.forward(), expected);

	try
	{
		nn.backward();
		assert(false);
	}
	catch (const std::logic_error&)
	{	}

	try
	{
		nn.sgd(0.1f);
		assert(false);
	}
	catch (const std::logic_error&)
	{	}

	// Reject incompatible workspace.

	s_model_spec incompatible = spec;
	incompatible.input_size = 3;

	workspace bad_ws(incompatible, 1, false);

	try
	{
		mlp invalid(params, bad_ws);
		assert(false);
	}
	catch (const std::invalid_argument&)
	{	}
}

/*
	End-to-end learning test.
*/

static void	test_xor(const char *path)
{
	const s_model_spec spec = {
		2, 2, 1, {{8, ACT_TANH}}
	};

	const e_init_func methods[] = {
		INIT_AUTO,
		INIT_AUTO
	};

	create_minitensor(path, spec);

	minitensor	params(path);
	workspace	ws(spec, 4, true);
	mlp			nn(params, ws);

	nn.initialize(methods, 2, 42, 54);

	const float X[] = {
		0, 0,
		0, 1,
		1, 0,
		1, 1
	};

	fill(ws.A(0), X);

	ws.labels()[0] = 0;
	ws.labels()[1] = 1;
	ws.labels()[2] = 1;
	ws.labels()[3] = 0;

	for (size_t epoch = 0; epoch < 2000; epoch++)
	{
		matrix logits = nn.forward();
		matrix dZ = ws.dZ(1);

		loss(logits, dZ, ws.labels());

		nn.backward();
		nn.sgd(0.1f);
	}

	// Check final predictions.

	matrix output = nn.forward();

	for (size_t r = 0; r < 4; r++)
	{
		const uint8_t predicted =
			(output.at(r, 1) > output.at(r, 0)) ? 1 : 0;

		assert(predicted == ws.labels()[r]);
	}

	// Check final loss.

	matrix dZ = ws.dZ(1);

	assert(loss(output, dZ, ws.labels()) < 0.05);
}

int	main(void)
{
	char directory[] = "/tmp/openn-mlp-XXXXXX";

	assert(mkdtemp(directory) != NULL);

	const std::string path = std::string(directory) + "/model.mt";

	test_execution(path.c_str());
	assert(unlink(path.c_str()) == 0);

	test_initialization(path.c_str());
	assert(unlink(path.c_str()) == 0);

	test_layer_limits(path.c_str(), 0);
	assert(unlink(path.c_str()) == 0);

	test_layer_limits(path.c_str(), MAX_HIDDEN_LAYERS);
	assert(unlink(path.c_str()) == 0);

	test_xor(path.c_str());
	assert(unlink(path.c_str()) == 0);

	assert(rmdir(directory) == 0);

	return (0);
}
