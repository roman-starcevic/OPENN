#pragma once

#include <cstring>
#include <algorithm>
#include <stdexcept>
#include <cfloat>

#include "../mlp/mlp.hpp"
#include "../loader/loader.hpp"
#include "../metrics/metrics.hpp"
#include "../trainer/trainer.hpp"

class inferer
{
	private:
		minitensor		params_;
		workspace			ws_;
		mlp					nn_;

	public:
		inferer(const char *minitensor_path, size_t max_batch = DFT_BATCH)
		:	params_(minitensor_path), ws_(params_.spec(), max_batch, false), nn_(params_, ws_)
		{	}

		void				predict(const float *inputs, size_t count, uint8_t *predictions);
		void				predict(const matrix& inputs, uint8_t *predictions);

		s_metrics			evaluate(loader& data);

		const s_model_spec& spec(void)		const	{	return (params_.spec());	}
		size_t				max_batch(void)	const	{	return (ws_.max_batch());	}

	private:
		/* forbidden */
		inferer(const inferer& other);
		inferer& operator= (const inferer& other);

};
