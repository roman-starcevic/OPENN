#include "dataset.hpp"

/*
inspi
https://stackoverflow.com/questions/8286668/how-to-read-mnist-data-in-c
https://stackoverflow.com/questions/12993941/how-can-i-read-the-mnist-dataset-with-c
we output it in litle endian
*/
static uint32_t	read_u32_be(const uint8_t *addr)
{
	return (((uint32_t)addr[0] << 24) |
			((uint32_t)addr[1] << 16) |
			((uint32_t)addr[2] << 8) |
			(uint32_t)addr[3]);
}

static uint8_t	*map_file(const char *path, size_t& size, size_t min_size)
{
	if (!path || !path[0])
		throw std::invalid_argument("dataset::map_file: invalid path");

	int				fd = open(path, O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		throw std::runtime_error("dataset::map_file: open() failed");

	struct stat		st;

	if (fstat(fd, &st) || !S_ISREG(st.st_mode) || (size_t)st.st_size < min_size || (size_t)st.st_size > SIZE_MAX)
	{
		close(fd);
		throw std::runtime_error("dataset::map_file: invalid file");
	}

	const size_t	byte_size = st.st_size;
	void			*mapping = mmap(NULL, byte_size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
	const int		close_ret = close(fd);

	if (mapping == MAP_FAILED)
		throw std::runtime_error("dataset::map_file: mmap() failedd");

	if (close_ret)
	{
		munmap(mapping, byte_size);
		throw std::runtime_error("dataset::map_file: close() failed");
	}

	size = byte_size;

	return ((uint8_t*)mapping);
}

dataset::dataset(const char *img_path, const char *lbl_path, const s_dataset_opt& opt)
:	images_(NULL),
	labels_(NULL),
	images_size_(0),
	labels_size_(0),
	count_(0),
	opt_(opt)
{
	// class can be max: UINT8_MAX - label_offset
	if (!opt_.classes || opt_.classes > 256u - opt_.label_offset)
		throw std::invalid_argument("dataset: invalid class range, max 256 - label_offset");

	try
	{
		images_ = map_file(img_path, images_size_, DATASET_IMG_HDR_SIZE);
		labels_ = map_file(lbl_path, labels_size_, DATASET_LBL_HDR_SIZE);

		// check mAGIC
		if (read_u32_be(images_) != 2051)
			throw std::runtime_error("dataset: invalid magic number for images file");
		if (read_u32_be(labels_) != 2049)
			throw std::runtime_error("dataset: invalid magic number for labels file");

		// element count
		count_ = read_u32_be(images_ + 4);
		if (!count_ || count_ != read_u32_be(labels_ + 4))
			throw std::runtime_error("dataset: count mismatch for img and lbl files");

		// check dim
		if (read_u32_be(images_ + 8) != DATASET_IMG_SIDE || read_u32_be(images_ + 12) != DATASET_IMG_SIDE)
			throw std::runtime_error("dataset: bad dim for img file");

		// check size conformity
		const size_t pixels_size = images_size_ - DATASET_IMG_HDR_SIZE;

		if (pixels_size % DATASET_IMG_SIZE || 
			pixels_size / DATASET_IMG_SIZE != count_ ||
			labels_size_ - DATASET_LBL_HDR_SIZE != count_)
			throw std::runtime_error("dataset: invalid file size");

		// check every labels

		for (size_t i = 0; i < count_; i++)
		{
			const size_t label = *label_addr(i);

			if (label < opt_.label_offset || label - opt_.label_offset >= opt_.classes)
				throw std::runtime_error("dataset: invalid label");
		}
	}
	catch ( ... )
	{
		if (images_size_)
			munmap(images_, images_size_);
		if (labels_size_)
			munmap(labels_, labels_size_);

		throw ;
	}
}

dataset::~dataset(void)
{
	munmap(images_, images_size_);
	munmap(labels_, labels_size_);
}

void dataset::read_batch(const size_t	*indices, matrix& input, uint8_t *labels) const
{
	const size_t batch = input.get_row();

	// check all arg form user (sight ...)
	if (!indices || !labels || !input.get_data() || !batch || input.get_col()!= DATASET_IMG_SIZE)
		throw std::invalid_argument("dataset::read_batch: bad call");

	// check all indices form user (sight again ...)
	for (size_t i = 0; i < batch; i++)
	{
		if (indices[i] >= count_)
			throw std::out_of_range("dataset::read_batch: invalid index");
	}

	for (size_t i = 0; i < batch; i++)
	{
		const size_t	index = indices[i];
		const uint8_t	*img = img_addr(index);

		if (opt_.transpose)
		{
			for (size_t y = 0; y < DATASET_IMG_SIDE; y++)
				for (size_t x = 0; x < DATASET_IMG_SIDE; x++)
					input.at(i, y * DATASET_IMG_SIDE + x) = img[x * DATASET_IMG_SIDE + y] / 255.0f;
		}
		else
		{
			for (size_t j = 0; j < DATASET_IMG_SIZE; j++)
				input.at(i, j) = img[j] / 255.0f;
		}

		labels[i] = *label_addr(index) - opt_.label_offset;
	}
}
