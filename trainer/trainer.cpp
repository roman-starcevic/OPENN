#include "trainer.hpp"

void		trainer::init(const s_init_config& config)
{
	for (size_t i = 0; i < params_.n_layers(); i++)
	{
		const e_init_func func = config.functions[i];
		if (func != INIT_AUTO && func != INIT_HE && func != INIT_XAVIER && func != INIT_LECUN && func != INIT_ZERO)
		    throw std::invalid_argument("trainer: invalid weight init func");
	}

	ready_ = false;
	nn_.initialize(config.functions, params_.n_layers(), config.rng_seed, config.rng_stream);
	n_epochs_completed_ = 0;
	ready_ = true;
}

void		trainer::init(uint64_t seed, uint64_t stream)
{	init(s_init_config(seed, stream));	}

void		trainer::require_ready(void)	const
{
	if (!ready_)
		throw std::logic_error("trainer: initialize model first");
}

void		trainer::check_epoch(loader& data, float learning_rate)
{
	require_ready();

	if (!(learning_rate > 0.0f && learning_rate <= FLT_MAX))
		throw std::invalid_argument("trainer::check_epoch: invalid learning rate");
	if (data.data().input_size() != spec().input_size || data.data().n_classes() != spec().output_size)
		throw std::invalid_argument("trainer::check_epoch: incompatible dataset");
	if (n_epochs_completed_ == SIZE_MAX)
		throw std::overflow_error("trainer::check_epoch: epoch counter overflow, wtf");
}

s_metrics	trainer::exec_epoch(loader& data, float learning_rate)
{
	try
	{
		if (!ws_.training() || learning_rate <= 0.0 || learning_rate > FLT_MAX)
			throw std::invalid_argument("trainer::exec_epoch: bad call");

		s_metrics	out = {};
		double		value; // use in lwhile oop
		double		total_loss = 0.0;
		
		data.reset();

		const double start = metrics_now();

		while (data.has_next())
		{
			const size_t	batch = data.next(ws_);
			matrix			logits = nn_.forward();

			out.n_correct += count_correct(logits, ws_.labels());

			matrix			dZ = ws_.dZ(ws_.n_layers() - 1);
			
			value = loss(logits, dZ, ws_.labels());
			nn_.backward();
			nn_.sgd(learning_rate);

			total_loss += value * batch;
			out.n_samples += batch;
		}

		out.loss = total_loss / out.n_samples;
		out.elapsed_seconds = metrics_now() - start;

		n_epochs_completed_++;

		return (out);
	}
	catch( ... )
	{
		// if an exception occurs after a partial SGD
		ready_ = false;
		throw ;
	}
}

s_metrics	trainer::train_epoch(loader& data, float learning_rate)
{
	check_epoch(data, learning_rate);
	return (exec_epoch(data, learning_rate));
}

s_metrics	trainer::train_epoch(loader& data, float learning_rate, rng& random)
{
	check_epoch(data, learning_rate);

	const double	start = metrics_now();

	data.reset();
	data.shuffle(random);

	s_metrics	res = exec_epoch(data, learning_rate);
	res.elapsed_seconds = metrics_now() - start;

	return (res);
}

s_metrics	trainer::train(loader& data, const s_train_config& config)
{
	check_epoch(data, config.learn_rate);

	if (!config.n_epochs || config.n_epochs > SIZE_MAX - n_epochs_completed_)
		throw std::invalid_argument("trainer::train: bad call");

	s_metrics		res = {};
	const double	start = metrics_now();

	for (size_t i = 0; i < config.n_epochs; i++)
	{
		data.restore_order();
		if (config.shuffle)
		{
			// unsigned wrap arround, controlled overflow ;)
			rng	random(config.rng_seed + (uint64_t)n_epochs_completed_, config.rng_stream);
			data.shuffle(random);
		}
		res = merge_metrics(res, exec_epoch(data, config.learn_rate));
	}

	res.elapsed_seconds = metrics_now() - start;

	return (res);
}

s_metrics	trainer::evaluate(loader& data)
{
	require_ready();
	
	data.restore_order();

	s_metrics	out = {};
	double		value; // use in lwhile oop
	double		total_loss = 0.0;
	
	data.reset();

	const double start = metrics_now();

	while (data.has_next())
	{
		const size_t	batch = data.next(ws_);
		matrix			logits = nn_.forward();

		out.n_correct += count_correct(logits, ws_.labels());

		value = loss_infer(logits, ws_.labels());

		total_loss += value * batch;
		out.n_samples += batch;
	}

	out.loss = total_loss / out.n_samples;
	out.elapsed_seconds = metrics_now() - start;

	return (out);
}

void		trainer::save(const char *path)	const
{
	require_ready();
	params_.save(path);
}
