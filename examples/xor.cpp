#include "../mlp/mlp.hpp"
#include "../loss/loss.hpp"

#include <cmath>
#include <cstdlib>
#include <string>
#include <stdexcept>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <unistd.h>

#define EPOCHS          2000
#define LEARNING_RATE   0.1f
#define SEED            42
#define STREAM          54

static void	fill(matrix m, const float *values)
{
	for (size_t r = 0; r < m.get_row(); r++)
		for (size_t c = 0; c < m.get_col(); c++)
			m.at(r, c) = values[r * m.get_col() + c];
}

static void	train_xor(mlp& nn, workspace& ws)
{
	const float X[] = {
						0, 0,
						0, 1,
						1, 0,
						1, 1};

	ws.set_batch(4);
	fill(ws.A(0), X);

	ws.labels()[0] = 0;
	ws.labels()[1] = 1;
	ws.labels()[2] = 1;
	ws.labels()[3] = 0;

	std::cout << "\nTraining XOR model ...\n\n";

	for (size_t epoch = 0; epoch < EPOCHS; epoch++)
	{
		matrix 			logits = nn.forward();
		matrix 			dZ = ws.dZ(ws.n_layers() - 1);

		const double	L = loss(logits, dZ, ws.labels());

		nn.backward();
		nn.sgd(LEARNING_RATE);

		if (epoch == 0 || (epoch + 1) % 100 == 0)
		{
			std::cout << "Epoch " << std::setw(4) << epoch + 1
					  << "/" << EPOCHS
					  << " | Loss: " << std::fixed
					  << std::setprecision(6) << L
					  << std::endl;
		}
	}
}

static void	evaluate_xor(mlp& nn, workspace& ws)
{
	matrix	output = nn.forward();
	size_t	correct = 0;

	std::cout << "\nEvaluation\n";
	std::cout << "-------------------------------\n";

	for (size_t r = 0; r < 4; r++)
	{
		const unsigned int predicted =
			(output.at(r, 1) > output.at(r, 0)) ? 1 : 0;

		if (predicted == ws.labels()[r])
			correct++;

		std::cout << r / 2 << " XOR " << r % 2
				  << " = " << predicted
				  << " | Expected: " << (int)ws.labels()[r]
				  << (predicted == ws.labels()[r] ? " [OK]" : " [FAIL]")
				  << std::endl;
	}

	matrix dZ = ws.dZ(ws.n_layers() - 1);

	const double L = loss(output, dZ, ws.labels());

	std::cout << "\nAccuracy: " << correct * 100.0 / 4.0 << "%"
			  << "\nFinal loss: " << L
			  << std::endl;

	if (correct != 4 || !(L < 0.05))
		throw std::runtime_error("XOR training failed");
}

static bool	parse_input(const std::string& line, char& a, char& b)
{
	std::istringstream	input(line);
	char				extra;

	if (!(input >> a >> b))
		return (false);

	if ((a != '0' && a != '1')
		|| (b != '0' && b != '1'))
		return (false);

	if (input >> extra)
		return (false);

	return (true);
}

static void	prompt(mlp& nn, workspace& ws)
{
	// for only one input (short cut to not cut and repon model)
	// this is a hack dont do this in benchmark mode
	ws.set_batch(1);

	std::cout << "\nInteractive XOR inference\n";
	std::cout << "-------------------------------\n";
	std::cout << "Enter two binary digits (e.g. 0 1 or 01).\n";
	std::cout << "Enter 'q' or 'quit' to exit.\n\n";

	std::string	line;

	while (true)
	{
		std::cout << "xor -> " << std::flush;

		if (!std::getline(std::cin, line))
			break ;

		if (line == "q" || line == "quit")
			break ;

		char	a;
		char	b;

		if (!parse_input(line, a, b))
		{
			std::cerr << "Invalid input: expected two binary digits.\n";
			continue ;
		}

		matrix	input = ws.A(0);

		input.at(0, 0) = (float)(a - '0');
		input.at(0, 1) = (float)(b - '0');

		const matrix		output = nn.forward();
		const unsigned int	predicted = (output.at(0, 1) > output.at(0, 0)) ? 1 : 0;

		// softmax
		const double 		confidence = 1.0 / (1.0 + std::exp((double)output.at(0, 1 - predicted) - (double)output.at(0, predicted)));

		std::cout << a << " XOR " << b
				  << " = " << predicted
				  << " | Confidence: "
				  << std::fixed << std::setprecision(2)
				  << confidence * 100.0 << "%\n"
				  << std::endl;
	}

	std::cout << "\nGoodbye." << std::endl;
}

static void	run(const char *path)
{
	const s_model_spec	spec = {2, 2, 1, {{8, ACT_TANH}}};

	const e_init_func	methods[] = {INIT_AUTO, INIT_AUTO};

	create_minitensor(path, spec);

	minitensor			params(path);
	workspace			ws(spec, 4, true);
	mlp					nn(params, ws);

	nn.initialize(methods, 2, SEED, STREAM);

	std::cout << "================================\n";
	std::cout << " OPENN | XOR Neural Network\n";
	std::cout << "================================\n";
	std::cout << " Architecture : 2 -> 8 -> 2\n";
	std::cout << " Activation   : Tanh\n";
	std::cout << " Optimizer    : SGD\n";
	std::cout << " Parameters   : (2 * 8 + 8) + (8 * 2 + 2) = 24 + 18 = 42\n";
	std::cout << " Epochs       : " << EPOCHS << "\n";
	std::cout << " Learning rate: " << LEARNING_RATE << "\n";
	std::cout << "================================\n";

	train_xor(nn, ws);

	evaluate_xor(nn, ws);

	prompt(nn, ws);
}

int	main(void)
{
	char	directory[] = "/tmp/openn-xor-XXXXXX";

	if (!mkdtemp(directory))
	{
		std::cerr << "Error: cannot create temporary directory\n";
		return (1);
	}

	const std::string path = std::string(directory) + "/model.mt";

	int status = 0;

	try
	{
		run(path.c_str());
	}
	catch (const std::exception& e)
	{
		std::cerr << "Error: " << e.what() << std::endl;
		status = 1;
	}

	unlink(path.c_str());
	rmdir(directory);

	return (status);
}
