#include "../openn.hpp"
#include <iostream>
#include <iomanip>
#include <stdexcept>

// imutable
#define N_CLASSES	10
#define LABEL_OFF	0
#define SHUFFLE		false
#define	INPUT_SIZE	784
#define OUTPUT_SIZE	10

// mutable
#define BATCH		32
#define EPOCHS		10
#define LEARN_RATE	0.1f


static void	print(const s_metrics& m)
{
	std::cout	<< std::fixed << std::setprecision(6)
				<< "loss= " << m.loss << " accuracy= " << m.accuracy() * 100.0
				<< "% seconds= " << m.elapsed_seconds
				<< " sample/s= " << m.samples_per_second() << '\n';
}

int	main(int ac, char **av)
{
	if (ac != 6)
	{
		std::cerr << "Usage: " << av[0] << " train-images train-labels test-images test-labels output.mt\n";
		return (1);
	}
	
	try
	{
		const s_dataset_opt	opt = {N_CLASSES, LABEL_OFF, SHUFFLE};

		dataset				training(av[1], av[2], opt);
		dataset				testing(av[3], av[4], opt);
		
		loader				train_data(training);
		loader				test_data(testing);

		// feel free to modify the raw value to experiment different architectures
		const s_model_spec	spec = {INPUT_SIZE, OUTPUT_SIZE, 1, {{64, ACT_SIGMOID}}};

		trainer				trainer_instance(spec, BATCH);
		trainer_instance.init(DFT_RNG_SEED, DFT_RNG_STREAM_1);

		rng					rng_instance(DFT_RNG_SEED, DFT_RNG_STREAM_2);

		for (size_t i = 0; i < EPOCHS; i++)
		{
			std::cout << "epoch " << i + 1 << ": ";
			print(trainer_instance.train_epoch(train_data, LEARN_RATE, rng_instance));

		}

		trainer_instance.save(av[5]);

		// test after training, no gradient worksapce needed

		inferer	infer_instance(av[5], BATCH);

		std::cout << "test: ";
		print(infer_instance.evaluate(test_data));
	}
	catch (const std::exception& e)
	{
		std::cerr << "error: " << e.what() << '\n';
		return (1);
	}

	return (0);
}
