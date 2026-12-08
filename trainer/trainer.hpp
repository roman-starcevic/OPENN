#pragma once

#include <cfloat>
#include <stdexcept>

#include "../mlp/mlp.hpp"
#include "../loader/loader.hpp"
#include "../metrics/metrics.hpp"
#include "../loss/loss.hpp"

#define DFT_RNG_SEED		42
#define DFT_RNG_STREAM_1	54
#define DFT_RNG_STREAM_2	55
#define DFT_EPOCHS			10
#define DFT_LR				0.1f
#define DFT_SHUFFLE			true
#define DFT_BATCH			32

struct s_init_config
{
	e_init_func	functions[MAX_LAYERS];

	// for random init of weights
	uint64_t	rng_seed;
	uint64_t	rng_stream;

	explicit s_init_config(uint64_t seed = DFT_RNG_SEED, uint64_t stream = DFT_RNG_STREAM_1)
	:	rng_seed(seed), rng_stream(stream)
	{	for (size_t i = 0; i < MAX_LAYERS; i++)	functions[i] = INIT_AUTO;	}
};

struct s_train_config
{
	size_t		n_epochs;
	float		learn_rate;
	bool		shuffle;

	// for shuffling epoch
	uint64_t	rng_seed;
	uint64_t	rng_stream;

	s_train_config(void)
	:	n_epochs(DFT_EPOCHS), learn_rate(DFT_LR), shuffle(DFT_SHUFFLE),
		rng_seed(DFT_RNG_SEED), rng_stream(DFT_RNG_STREAM_2)
	{	}
};

class trainer
{
	private:
		minitensor	params_;
		workspace	ws_;
		mlp			nn_;
		size_t		n_epochs_completed_;
		bool		ready_;

		s_metrics	exec_epoch(loader& data, float learning_rate);
		void		require_ready(void)	const;
		void		check_epoch(loader& data, float learning_rate);

	public:
		trainer(const s_model_spec& spec, size_t max_batch = DFT_BATCH)
		:	params_(spec), ws_(params_.spec(), max_batch, true), nn_(params_, ws_),
			n_epochs_completed_(0), ready_(false)
		{	}

		trainer(const char *minitensor_path, size_t max_batch = DFT_BATCH)
		:	params_(minitensor_path), ws_(params_.spec(), max_batch, true), nn_(params_, ws_),
			n_epochs_completed_(0), ready_(true)
		{	}

		void		init(const s_init_config& config = s_init_config());
		void		init(uint64_t seed, uint64_t stream = DFT_RNG_STREAM_1);

		// use current order
		s_metrics	train_epoch(loader& data, float learning_rate);
		// shuffles current order
		s_metrics	train_epoch(loader& data, float learning_rate, rng& random);
		// restore order, and run all epochs with rng shuffle
		s_metrics	train(loader& data, const s_train_config& config);

		s_metrics	evaluate(loader& data);

		void		save(const char *path)	const;

		/* getters */
		const s_model_spec& spec(void)					const
		{	return (params_.spec());	}

		size_t				n_epochs_completed(void)	const
		{	return (n_epochs_completed_);	}

		size_t				max_batch(void)				const
		{	return (ws_.max_batch());	}

		bool				ready(void)					const
		{	return (ready_);	}
	
	private:
		trainer(const trainer& other);
		trainer& operator= (const trainer& other);

};
