#include "inferer.hpp"


static void check_input(float value)
{
	if (!(value >= -FLT_MAX && value <= FLT_MAX))
		throw std::invalid_argument("inferer::check_input: non-finite input");
}

void	inferer::predict(const float *inputs, size_t count, uint8_t *predictions)
{
	if (!count)
		return ;
	
	const size_t	width = spec().input_size;

	if (!inputs || !predictions || count > SIZE_MAX / sizeof(float) / width)
		throw std::invalid_argument("inferer::predict: bad call");

	for (size_t offset = 0; offset < count;)
	{
		const size_t	batch = std::min(count - offset, ws_.max_batch());
		ws_.set_batch(batch);

		matrix			X = ws_.A(0);
		const float		*src = inputs + offset * width;

		for (size_t i = 0; i < batch * width; i++)
			check_input(src[i]);

		std::memcpy(X.get_data(), src, batch * width * sizeof(float));

		const matrix	logits = nn_.forward();

		for (size_t r = 0; r < batch; r++)
			predictions[offset + r] = (uint8_t)argmax(logits, r);
		
		offset += batch;
	}
}

void	inferer::predict(const matrix& inputs, uint8_t *predictions)
{
	if (inputs.get_col() != spec().input_size)
		throw std::invalid_argument("inferer: incompatible input width");
	if (!inputs.get_row())
		return ;
	if (!inputs.get_data() || !predictions)
		throw std::invalid_argument("inferer: invalid prediction buffers");

	if (inputs.contiguous_rows())
		return (predict(inputs.get_data(), inputs.get_row(), predictions));

	const size_t count = inputs.get_row();

	for (size_t offset = 0; offset < count;)
	{
		const size_t	batch = std::min(count - offset, ws_.max_batch());
		ws_.set_batch(batch);

		matrix			X = ws_.A(0);

		for (size_t r = 0; r < batch; r++)
			for (size_t c = 0; c < X.get_col(); c++)
			{
				const float value = inputs.at(offset + r, c);
				check_input(value);
				X.at(r, c) = value;
			}

		const matrix	logits = nn_.forward();

		for (size_t r = 0; r < batch; r++)
			predictions[offset + r] = (uint8_t)argmax(logits, r);

		offset += batch;
	}
}

s_metrics inferer::evaluate(loader& data)
{
	data.restore_order();

	s_metrics	out = {};
	double		value;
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
