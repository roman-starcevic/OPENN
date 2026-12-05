#pragma once

#include <stddef.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <sys/stat.h>
#include <sys/mman.h>

#include "../spec/spec.hpp"
#include "../memory/memory.hpp"

#define MT_HEADER_SIZE	128

// MT_INFER is Read Only
// MT_TRAIN is Read/Write
enum e_minitensor_mode
{	MT_INFER, MT_TRAIN	};

void create_minitensor(const char *path, const s_model_spec& spec);

class minitensor
{
	private:
		uint8_t				*addr_;
		size_t				file_size_;
		s_model_spec		spec_;
		s_parameters_layout	layout_;
		e_minitensor_mode	mode_;

	public:
		minitensor(const char *path, e_minitensor_mode mode);
		~minitensor(void);
		
		void	save(const char *destination)	const;

		const s_model_spec& spec(void)			const
		{	return (spec_);	}

		const s_parameters_layout& layout(void)	const
		{	return (layout_);	}

		size_t	n_layers(void)			const
		{	return (layout().n_layer);	}

		size_t file_size(void)					const
		{	return (file_size_);	}

		const uint8_t	*data_ui8(void)			const
		{	return (addr_ + MT_HEADER_SIZE);	}

		uint8_t	*writable_data(void)
		{
			if (mode_ != MT_TRAIN)
				throw std::logic_error("minitensor: read-only mapping");
			return (addr_ + MT_HEADER_SIZE);
		}

	private:
		/*	forbidden */
		minitensor(const minitensor& other);
		minitensor& operator= (const minitensor& other);
	
};
