#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdexcept>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>

#include "../matrix/matrix.hpp"

#define DATASET_IMG_HDR_SIZE 16
#define DATASET_LBL_HDR_SIZE 8

#define DATASET_IMG_SIDE	28
#define DATASET_IMG_SIZE	784 // DATASET_IMG_SIDE * DATASET_IMG_SIDE

struct			s_dataset_opt
{
	uint16_t	classes;
	uint8_t		label_offset;
	bool		transpose;
};

class dataset
{
	private:
		uint8_t			*images_;
		uint8_t			*labels_;

		size_t			images_size_;
		size_t			labels_size_;
		size_t			count_;

		s_dataset_opt	opt_;

	public:

		dataset(const char *img_path, const char *lbl_path, const s_dataset_opt& opt);
		~dataset(void);

		size_t	count(void)				const	{	return (count_);	}
		size_t	input_size(void)		const	{	return (DATASET_IMG_SIZE);	}
		size_t	n_classes(void)			const	{	return (opt_.classes);	}
		uint8_t	*img_addr(size_t i)		const	{	return (images_ + DATASET_IMG_HDR_SIZE + (i * DATASET_IMG_SIZE));	}
		uint8_t	*label_addr(size_t i)	const	{	return (labels_ + DATASET_LBL_HDR_SIZE + i);	}

		void	read_batch(const size_t	*indices, matrix& input, uint8_t *labels) const;

	private:
		/*forbidden */
		dataset(const dataset& other);
		dataset& operator= (const dataset& other);
	
};
