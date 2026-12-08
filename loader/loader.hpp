#pragma once

#include <algorithm>
#include <vector>
#include <stdexcept>

#include "../dataset/dataset.hpp"
#include "../workspace/workspace.hpp"
#include "../rng/rng.hpp"

struct s_sample_range
{
	size_t	first;
	size_t	count;
};

class loader
{
	private:
		const dataset&		data_;
		size_t				*indices_;
		size_t				count_;
		size_t				cursor_;
		std::vector<size_t>	owned_;
		std::vector<size_t> initial_;
		size_t				first_;

	public:
		loader(const dataset& data, size_t *indices, size_t count);
		explicit loader(const dataset& data);
		loader(const dataset& data, const s_sample_range& range);

		void			restore_order(void);
		size_t			count(void)		const	{ return (count_); }
		const dataset&	data(void)		const	{ return (data_); }

		void			shuffle(rng& random);
		size_t			next(workspace& ws);

		void			reset(void)				{	cursor_ = 0;	}
		bool			has_next(void)	const	{	return (cursor_ < count_);	}
		size_t			remaining(void)	const	{	return (count_ - cursor_);	}

	private:
		/* forbidden */
		loader(const loader& other);
		loader& operator= (const loader& other);

};
