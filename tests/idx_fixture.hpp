#pragma once

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <stdint.h>
#include <unistd.h>
#include <fstream>
#include <stdexcept>
#include <string>

#ifdef NDEBUG
# error "Tests require assertions"
#endif

// Independent, small IDX fixture: 5 images, labels 1..5.
class idx_fixture
{
private:
	std::string dir_, images_, labels_;
	idx_fixture(const idx_fixture&);
	idx_fixture& operator=(const idx_fixture&);

	void cleanup() const
	{
		unlink(images_.c_str());
		unlink(labels_.c_str());
		rmdir(dir_.c_str());
	}

public:
	enum defect
	{
		VALID, BAD_IMAGE_MAGIC, BAD_LABEL_MAGIC, BAD_COUNT,
		BAD_DIMENSIONS, SHORT_HEADER, SHORT_IMAGE, SHORT_LABEL,
		EXTRA_IMAGE_BYTE, EXTRA_LABEL_BYTE, LABEL_TOO_LOW, LABEL_TOO_HIGH
	};

	idx_fixture()
	{
		char path[] = "/tmp/openn-idx-XXXXXX";
		if (!mkdtemp(path))
			throw std::runtime_error("mkdtemp failed");
		try
		{
			dir_ = path;
			images_ = dir_ + "/images";
			labels_ = dir_ + "/labels";
			write(VALID);
		}
		catch (...) { cleanup(); rmdir(path); throw; }
	}

	~idx_fixture() { cleanup(); }

	const char* images() const { return images_.c_str(); }
	const char* labels() const { return labels_.c_str(); }

	static uint8_t pixel(size_t image, size_t offset)
	{
		if (offset == 1) return 255;
		if (offset == 28) return 128;
		if (offset == 783) return (uint8_t)(17 + image);
		return (uint8_t)(20 * image);
	}

	void write(defect fault)
	{
		uint8_t ih[] = {0,0,8,3, 0,0,0,5, 0,0,0,28, 0,0,0,28};
		uint8_t lh[] = {0,0,8,1, 0,0,0,5};
		if (fault == BAD_IMAGE_MAGIC) ih[3] = 4;
		if (fault == BAD_LABEL_MAGIC) lh[3] = 2;
		if (fault == BAD_COUNT) lh[7] = 4;
		if (fault == BAD_DIMENSIONS) ih[15] = 27;
		std::ofstream img(images(), std::ios::binary | std::ios::trunc);
		std::ofstream lbl(labels(), std::ios::binary | std::ios::trunc);
		img.write(reinterpret_cast<const char*>(ih), fault == SHORT_HEADER ? 15 : 16);
		lbl.write(reinterpret_cast<const char*>(lh), 8);
		if (fault != SHORT_HEADER)
			for (size_t i = 0; i < 5; ++i)
			{
				uint8_t pixels[784];
				for (size_t j = 0; j < 784; ++j)
					pixels[j] = pixel(i, j);
				img.write(reinterpret_cast<const char*>(pixels),
					fault == SHORT_IMAGE && i == 4 ? 783 : 784);
			}
		for (size_t i = 0; i < (fault == SHORT_LABEL ? 4u : 5u); ++i)
		{
			int label = (int)i + 1;
			if (i == 4 && fault == LABEL_TOO_LOW) label = 0;
			if (i == 4 && fault == LABEL_TOO_HIGH) label = 6;
			lbl.put((char)label);
		}
		if (fault == EXTRA_IMAGE_BYTE) img.put(0);
		if (fault == EXTRA_LABEL_BYTE) lbl.put(0);
		img.close();
		lbl.close();
		if (!img || !lbl) throw std::runtime_error("IDX fixture write failed");
	}
};

inline void check_pixel(float actual, uint8_t expected)
{
	assert(std::fabs((double)actual - (double)expected / 255.0) < 1e-7);
}
