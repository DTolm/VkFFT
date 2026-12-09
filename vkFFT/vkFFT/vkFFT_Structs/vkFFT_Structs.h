// This file is part of VkFFT
//
// Copyright (C) 2021 - present Dmitrii Tolmachev <dtolm96@gmail.com>
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#ifndef VKFFT_STRUCTS_H
#define VKFFT_STRUCTS_H

#include <memory.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef __STDC_FORMAT_MACROS
#define __STDC_FORMAT_MACROS
#endif
#include <inttypes.h>
#if(VKFFT_BACKEND==0)
#include "vulkan/vulkan.h"
#include "glslang/Include/glslang_c_interface.h"
#elif(VKFFT_BACKEND==1)
#include <nvrtc.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <cuComplex.h>
#elif(VKFFT_BACKEND==2)
#include <hip/hiprtc.h>
#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
#include <hip/hip_complex.h>
#elif(VKFFT_BACKEND==3)
#ifndef CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#endif
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif
#elif(VKFFT_BACKEND==4)
#include <ze_api.h>
#elif(VKFFT_BACKEND==5)
#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include "Foundation/Foundation.hpp"
#include "QuartzCore/QuartzCore.hpp"
#include "Metal/Metal.hpp"
#endif

#ifdef VKFFT_USE_QUADMATH_FP128
#include <quadmath.h>
#endif
//unified VkFFT container
typedef struct PfContainer PfContainer;
typedef union PfData PfData;

typedef union PfData {
	pfINT i; // int
	pfLD d; // long double
	PfContainer* c; // [2] complex
	PfContainer* dd; // [2] double-double __ibm128
} PfData;
struct PfContainer{
	int type; // 0 - uninitialized
			  // 1 - int, 2 - float, 3 - complex float; 
			  // + X0: 0 - half, 1 - float, 2 - double, 3 - double-double, 4 - fp128 (if available): - precision identifiers (only for strings now, all number values are in max pfLD precision for simplicity)
			  // 100 + X - variable name, containing same type as in X
			  
	PfData data; // memory contents of the container
	char* name; // name of the container
	int size; //  bytes allcoated in name
};

typedef struct {
	//WHDCN layout

	//required parameters:
	pfUINT FFTdim; //FFT dimensionality (1, 2 or 3)
	pfUINT size[VKFFT_MAX_FFT_DIMENSIONS]; // WHD -system dimensions

#if(VKFFT_BACKEND==0)
	VkPhysicalDevice* physicalDevice;//pointer to Vulkan physical device, obtained from vkEnumeratePhysicalDevices
	VkDevice* device;//pointer to Vulkan device, created with vkCreateDevice
	VkQueue* queue;//pointer to Vulkan queue, created with vkGetDeviceQueue
	VkCommandPool* commandPool;//pointer to Vulkan command pool, created with vkCreateCommandPool
	VkFence* fence;//pointer to Vulkan fence, created with vkCreateFence
	pfUINT isCompilerInitialized;//specify if glslang compiler has been intialized before (0 - off, 1 - on). Default 0
	pfUINT usePushDescriptors;//specify if push descriptors have been enabled on the device - then all descriptor sets updates at VkFFTAppend call will be issued with push descriptors. (0 - off, 1 - on). Default 0
#elif(VKFFT_BACKEND==1)
	CUdevice* device;//pointer to CUDA device, obtained from cuDeviceGet
	//CUcontext* context;//pointer to CUDA context, obtained from cuDeviceGet
	cudaStream_t* stream;//pointer to streams (can be more than 1), where to execute the kernels
	pfUINT num_streams;//try to submit CUDA kernels in multiple streams for asynchronous execution. Default 0, set to >=1 if you pass values in the stream pointer.
#elif(VKFFT_BACKEND==2)
	hipDevice_t* device;//pointer to HIP device, obtained from hipDeviceGet
	//hipCtx_t* context;//pointer to HIP context, obtained from hipDeviceGet
	hipStream_t* stream;//pointer to streams (can be more than 1), where to execute the kernels
	pfUINT num_streams;//try to submit HIP kernels in multiple streams for asynchronous execution. Default 0, set to >=1 if you pass values in the stream pointer.
#elif(VKFFT_BACKEND==3)
	cl_platform_id* platform;//not required
	cl_device_id* device;
	cl_context* context;
#elif(VKFFT_BACKEND==4)
	ze_device_handle_t* device;
	ze_context_handle_t* context;
	ze_command_queue_handle_t* commandQueue;
	uint32_t commandQueueID;
#elif(VKFFT_BACKEND==5)
	MTL::Device* device;
	MTL::CommandQueue* queue;
#endif

	//data parameters:
	pfUINT userTempBuffer; //buffer allocated by app automatically if needed to reorder Four step algorithm. Setting to non zero value enables manual user allocation (0 - off, 1 - on)

	pfUINT bufferNum;//Specify how many buffers are passed in buffer pointer. Default 1
	pfUINT tempBufferNum;//Specify how many buffers are passed in tempBuffer pointer. Default 1, tempBuffer allocated by app automatically if needed to reorder Four step algorithm. Setting to non zero value enables manual user allocation
	pfUINT inputBufferNum;//Specify how many buffers are passed in inputBuffer pointer. Default 1, if isInputFormatted is enabled
	pfUINT outputBufferNum;//Specify how many buffers are passed in outputBuffer pointer. Default 1, if isOutputFormatted is enabled
	pfUINT kernelNum;//Specify how many buffers are passed in kernel pointer. Default 1, if performConvolution is enabled

	//sizes are obligatory in Vulkan backend, optional in others
	pfUINT* bufferSize;//array of buffers sizes in bytes
	pfUINT* tempBufferSize;//array of temp buffers sizes in bytes. Default set to bufferSize sum, buffer allocated by app automatically if needed to reorder Four step algorithm. Setting to non zero value enables manual user allocation
	pfUINT* inputBufferSize;//array of input buffers sizes in bytes, if isInputFormatted is enabled
	pfUINT* outputBufferSize;//array of output buffers sizes in bytes, if isOutputFormatted is enabled
	pfUINT* kernelSize;//array of kernel buffers sizes in bytes, if performConvolution is enabled

#if(VKFFT_BACKEND==0)
	const VkBuffer* buffer;//pointer to array of buffers (or one buffer) used for computations
	VkBuffer* tempBuffer;//needed if reorderFourStep is enabled to transpose the array. Same sum size or bigger as buffer (can be split in multiple). Default 0. Setting to non zero value enables manual user allocation
	const VkBuffer* inputBuffer;//pointer to array of input buffers (or one buffer) used to read data from if isInputFormatted is enabled
	const VkBuffer* outputBuffer;//pointer to array of output buffers (or one buffer) used for write data to if isOutputFormatted is enabled
	const VkBuffer* kernel;//pointer to array of kernel buffers (or one buffer) used for read kernel data from if performConvolution is enabled
#elif(VKFFT_BACKEND==1)
	void* const* buffer;//pointer to array of buffers (or one buffer) used for computations
	void** tempBuffer;//needed if reorderFourStep is enabled to transpose the array. Needs to be at least the same size as buffer. Default 0. Setting to non zero value enables manual user allocation
	void* const* inputBuffer;//pointer to device buffers used to read data from if isInputFormatted is enabled
	void* const* outputBuffer;//pointer to device buffers used to read data from if isOutputFormatted is enabled
	void* const* kernel;//pointer to device buffers used to read kernel data from if performConvolution is enabled
#elif(VKFFT_BACKEND==2)
	void* const* buffer;//pointer to array of buffers (or one buffer) used for computations
	void** tempBuffer;//needed if reorderFourStep is enabled to transpose the array. Needs to be at least the same size as buffer. Default 0. Setting to non zero value enables manual user allocation
	void* const* inputBuffer;//pointer to device buffers used to read data from if isInputFormatted is enabled
	void* const* outputBuffer;//pointer to device buffers used to read data from if isOutputFormatted is enabled
	void* const* kernel;//pointer to device buffers used to read kernel data from if performConvolution is enabled
#elif(VKFFT_BACKEND==3)
	const cl_mem* buffer;//pointer to array of buffers (or one buffer) used for computations
	cl_mem* tempBuffer;//needed if reorderFourStep is enabled to transpose the array. Needs to be at least the same size as buffer. Default 0. Setting to non zero value enables manual user allocation
	const cl_mem* inputBuffer;//pointer to device buffers used to read data from if isInputFormatted is enabled
	const cl_mem* outputBuffer;//pointer to device buffers used to read data from if isOutputFormatted is enabled
	const cl_mem* kernel;//pointer to device buffers used to read kernel data from if performConvolution is enabled
#elif(VKFFT_BACKEND==4)
	void* const* buffer;//pointer to array of buffers (or one buffer) used for computations
	void** tempBuffer;//needed if reorderFourStep is enabled to transpose the array. Needs to be at least the same size as buffer. Default 0. Setting to non zero value enables manual user allocation
	void* const* inputBuffer;//pointer to device buffers used to read data from if isInputFormatted is enabled
	void* const* outputBuffer;//pointer to device buffers used to read data from if isOutputFormatted is enabled
	void* const* kernel;//pointer to device buffers used to read kernel data from if performConvolution is enabled
#elif(VKFFT_BACKEND==5)
	MTL::Buffer* const* buffer;//pointer to array of buffers (or one buffer) used for computations
	MTL::Buffer** tempBuffer;//needed if reorderFourStep is enabled to transpose the array. Needs to be at least the same size as buffer. Default 0. Setting to non zero value enables manual user allocation
	MTL::Buffer* const* inputBuffer;//pointer to device buffers used to read data from if isInputFormatted is enabled
	MTL::Buffer* const* outputBuffer;//pointer to device buffers used to read data from if isOutputFormatted is enabled
	MTL::Buffer* const* kernel;//pointer to device buffers used to read kernel data from if performConvolution is enabled
#endif
	pfUINT specifyOffsetsAtLaunch;//specify if offsets will be selected with launch parameters VkFFTLaunchParams (0 - off, 1 - on). Default 0

	pfUINT bufferOffset;//specify if VkFFT has to offset the first element position inside the buffer. In bytes. Default 0 
	pfUINT tempBufferOffset;//specify if VkFFT has to offset the first element position inside the temp buffer. In bytes. Default 0 
	pfUINT inputBufferOffset;//specify if VkFFT has to offset the first element position inside the input buffer. In bytes. Default 0 
	pfUINT outputBufferOffset;//specify if VkFFT has to offset the first element position inside the output buffer. In bytes. Default 0
	pfUINT kernelOffset;//specify if VkFFT has to offset the first element position inside the kernel. In bytes. Default 0
	
	pfUINT bufferSeparateComplexComponents; //specify if VkFFT has to manage buffer complex numbers as two buffers R and I, provided as (void*)[2] (0 - off, 1 - on)
	pfUINT tempBufferSeparateComplexComponents; //specify if VkFFT has to manage tempBuffer complex numbers as two buffers R and I, provided as (void*)[2] (0 - off, 1 - on)
	pfUINT inputBufferSeparateComplexComponents; //specify if VkFFT has to manage inputBuffer complex numbers as two buffers R and I, provided as (void*)[2] (0 - off, 1 - on)	
	pfUINT outputBufferSeparateComplexComponents; //specify if VkFFT has to manage outputBuffer complex numbers as two buffers R and I, provided as (void*)[2] (0 - off, 1 - on)	
	pfUINT kernelSeparateComplexComponents; //specify if VkFFT has to manage kernel complex numbers as two buffers R and I, provided as (void*)[2] (0 - off, 1 - on)
	//in SeparateComplexComponents mode, regular Offset (like bufferOffset) parameters specify offset of the real buffer, parameters below are used for offsets of the imaginary buffer
	pfUINT bufferOffsetImaginary;//specify if VkFFT has to offset the first element position inside the imaginary buffer. In bytes. Default 0 
	pfUINT tempBufferOffsetImaginary;//specify if VkFFT has to offset the first element position inside the imaginary temp buffer. In bytes. Default 0 
	pfUINT inputBufferOffsetImaginary;//specify if VkFFT has to offset the first element position inside the imaginary input buffer. In bytes. Default 0 
	pfUINT outputBufferOffsetImaginary;//specify if VkFFT has to offset the first element position inside the imaginary output buffer. In bytes. Default 0
	pfUINT kernelOffsetImaginary;//specify if VkFFT has to offset the first element position inside the imaginary kernel. In bytes. Default 0
	
	//optional: (default 0 if not stated otherwise)
#if(VKFFT_BACKEND==0)
	VkPipelineCache* pipelineCache;//pointer to Vulkan pipeline cache
	VkBuffer* stagingBuffer;//pointer to the user defined staging buffer (used internally for LUT data transfers)
	VkDeviceMemory* stagingBufferMemory;//pointer to the user defined staging buffer memory, associated with the stagingBuffer (used internally for LUT data transfers)
#endif
	pfUINT coalescedMemory;//in bytes, for Nvidia and AMD is equal to 32, Intel is equal 64, scaled for half precision. Gonna work regardles, but if specified by user correctly, the performance will be higher.
	pfUINT aimThreads;//aim at this many threads per block. Default 128
	pfUINT numSharedBanks;//how many banks shared memory has. Default 32
	pfUINT inverseReturnToInputBuffer;//return data to the input buffer in inverse transform (0 - off, 1 - on). isInputFormatted must be enabled
	pfUINT numberBatches;// N - used to perform multiple batches of initial data. Default 1
	pfUINT useUint64;// use 64-bit addressing mode in generated kernels
	pfUINT omitDimension[VKFFT_MAX_FFT_DIMENSIONS];//disable FFT for this dimension (0 - FFT enabled, 1 - FFT disabled). Default 0. Doesn't work for R2C dimension 0 for now. Doesn't work with convolutions.
	int performBandwidthBoost;//try to reduce coalsesced number by a factor of X to get bigger sequence in one upload for strided axes. Default: 2 for DCT, 2 for Bluestein's algorithm, 0 otherwise 
	pfUINT groupedBatch[VKFFT_MAX_FFT_DIMENSIONS];// try to force this many FFTs to be perfromed by one threadblock for each dimension
	int optimizePow2StridesTempBuffer; //try to break power of 2 strides with using a custom-strided tempBuffer for intermediate calculations (requires more memory if the transform was done without it before). (-1 - off, 0 - auto, 1 - on, 2 - on (automatically filled, do not use manually)). Default 1 on AMD, -1 otherwise. 
	pfUINT inStridePadTempBuffer; // if optimizePow2StridesTempBuffer is 1, pad this number of elements by (outStridePadTempBuffer-inStridePadTempBuffer) number of elements. Has to be a power of 2. Default 512.
	pfUINT outStridePadTempBuffer; // if optimizePow2StridesTempBuffer is 1, pad every inStridePadTempBuffer number of elements to outStridePadTempBuffer number of elements. Default 513.

	pfUINT doublePrecision; //perform calculations in double precision (0 - off, 1 - on).
	pfUINT quadDoubleDoublePrecision; //perform calculations in double-double quad precision (0 - off, 1 - on).
	pfUINT quadDoubleDoublePrecisionDoubleMemory; //perform calculations in double-double quad precision, while all memory storage is done in FP64.
	pfUINT halfPrecision; //perform calculations in half precision (0 - off, 1 - on)
	pfUINT halfPrecisionMemoryOnly; //use half precision only as input/output buffer. Input/Output have to be allocated as half, buffer/tempBuffer have to be allocated as float (out of place mode only). Specify isInputFormatted and isOutputFormatted to use (0 - off, 1 - on)
	pfUINT doublePrecisionFloatMemory; //use FP64 precision for all calculations, while all memory storage is done in FP32.

	pfUINT performR2C; //perform R2C/C2R decomposition (0 - off, 1 - on)
	pfUINT performDCT; //perform DCT transformation of the same type for all axes (X - DCT type, 1-4)
	pfUINT performDST; //perform DST transformation of the same type for all axes (X - DST type, 1-4)
	pfUINT performR2R[VKFFT_MAX_FFT_DIMENSIONS]; //set DCT/DST transformation per axis (0 - off, 1 for DCT-I, 2 for DCT-II, 3 for DCT-III, 4 for DCT-IV, 11 for DST-I, 12 for DST-II, 13 for DST-III, 14 for DST-IV). Overwritten by performDCT and performDST, if they are not 0.

	pfUINT disableMergeSequencesR2C; //disable merging of two real sequences to reduce calculations (0 - off, 1 - on)
	pfUINT forceCallbackVersionRealTransforms; //force callback version of R2C and R2R algorithms for all usecases (0 - off, 1 - on)

	pfUINT normalize; //normalize inverse transform (0 - off, 1 - on)
	pfUINT disableReorderFourStep; // disables unshuffling of Four step algorithm. Requires tempbuffer allocation (0 - off, 1 - on)
	pfINT useLUT; //switches from calculating sincos to using precomputed LUT tables (-1 - off, 0 - auto, 1 - on). Configured by initialization routine
	pfINT useLUT_4step; //switches from calculating sincos to using precomputed LUT tables for intermediate roots of 1 in the Four-step FFT algorithm. (-1 - off, 0 - auto, 1 - on). Configured by initialization routine
	pfUINT makeForwardPlanOnly; //generate code only for forward FFT (0 - off, 1 - on)
	pfUINT makeInversePlanOnly; //generate code only for inverse FFT (0 - off, 1 - on)

	pfUINT bufferStride[VKFFT_MAX_FFT_DIMENSIONS];//buffer strides - default set to x - x*y - x*y*z values
	pfUINT isInputFormatted; //specify if input buffer is padded - 0 - padded, 1 - not padded. For example if it is not padded for R2C if out-of-place mode is selected (only if numberBatches==1 and numberKernels==1)
	pfUINT isOutputFormatted; //specify if output buffer is padded - 0 - padded, 1 - not padded. For example if it is not padded for R2C if out-of-place mode is selected (only if numberBatches==1 and numberKernels==1)
	pfUINT inputBufferStride[VKFFT_MAX_FFT_DIMENSIONS];//input buffer strides. Used if isInputFormatted is enabled. Default set to bufferStride values
	pfUINT outputBufferStride[VKFFT_MAX_FFT_DIMENSIONS];//output buffer strides. Used if isInputFormatted is enabled. Default set to bufferStride values
	pfUINT swapTo2Stage4Step; //specify at which number to switch from 1 upload to 2 upload 4-step FFT, in case if making max sequence size lower than coalesced sequence helps to combat TLB misses. Default 0 - disabled.
	pfUINT swapTo3Stage4Step; //specify at which number to switch from 2 upload to 3 upload 4-step FFT, in case if making max sequence size lower than coalesced sequence helps to combat TLB misses. Default 0 - disabled. Must be at least 65536
	
	pfUINT considerAllAxesStrided;//will create plan for nonstrided axis similar as a strided axis - used with disableReorderFourStep to get the same layout for Bluestein kernel (0 - off, 1 - on)
	pfUINT keepShaderCode;//will keep shader code and print all executed shaders during the plan execution in order (0 - off, 1 - on)
	pfUINT printMemoryLayout;//will print order of buffers used in shaders (0 - off, 1 - on)

	pfUINT saveApplicationToString;//will save all compiled binaries to VkFFTApplication.saveApplicationString (will be allocated by VkFFT, deallocated with deleteVkFFT call). Currently disabled in Metal backend. (0 - off, 1 - on)

	pfUINT loadApplicationFromString;//will load all binaries from loadApplicationString instead of recompiling them (must be allocated by user, must contain what saveApplicationToString call generated previously in VkFFTApplication.saveApplicationString). Currently disabled in Metal backend. (0 - off, 1 - on). Mutually exclusive with saveApplicationToString
	void* loadApplicationString;//memory binary array through which user can load VkFFT binaries, must be provided by user if loadApplicationFromString = 1. Use rb/wb flags to load/save.

	pfUINT disableSetLocale;//disables all VkFFT attempts to set locale to C - user must ensure that VkFFT has C locale during the plan initialization. This option is needed for multithreading. Default 0.

	//optional Bluestein optimizations: (default 0 if not stated otherwise)
	pfUINT fixMaxRadixBluestein;//controls the padding of sequences in Bluestein convolution. If specified, padded sequence will be made of up to fixMaxRadixBluestein primes. Default: 2 for CUDA and Vulkan/OpenCL/HIP up to 1048576 combined dimension FFT system, 7 for Vulkan/OpenCL/HIP past after. Min = 2, Max = 13.
	pfUINT forceBluesteinSequenceSize;// force the sequence size to pad to in Bluestein's algorithm. Must be at least 2*N-1 and decomposable with primes 2-13.
	pfUINT useCustomBluesteinPaddingPattern;// force the sequence sizes to pad to in Bluestein's algorithm, but on a range. This number specifies the number of elements in primeSizes and in paddedSizes arrays. primeSizes - array of non-decomposable as radix scheme sizes - 17, 23, 31 etc. 
											  // paddedSizes - array of lengths to pad to. paddedSizes[i] will be the padding size for all non-decomposable sequences from primeSizes[i] to primeSizes[i+1] (will use default scheme after last one) - 42, 60, 64 for primeSizes before and 37+ will use default scheme (for example). Default is vendor and API-based specified in autoCustomBluesteinPaddingPattern.
	pfUINT* primeSizes; // described in useCustomBluesteinPaddingPattern
	pfUINT* paddedSizes; // described in useCustomBluesteinPaddingPattern

	pfUINT fixMinRaderPrimeMult;//start direct multiplication Rader's algorithm for radix primes from this number. This means that VkFFT will inline custom Rader kernels if sequence is divisible by these primes. Default is 17, as VkFFT has kernels for 2-13. If you make it less than 13, VkFFT will switch from these kernels to Rader.
	pfUINT fixMaxRaderPrimeMult;//switch from Mult Rader's algorithm for radix primes from this number. Current limitation for Rader is maxThreadNum/2+1, realistically you would want to switch somewhere on 30-100 range. Default is vendor-specific (currently ~40)

	pfUINT fixMinRaderPrimeFFT;//start FFT convolution version of Rader for radix primes from this number. Better than direct multiplication version for almost all primes (except small ones, like 17-23 on some GPUs). Must be bigger or equal to fixMinRaderPrimeMult. Deafult 29 on AMD and 17 on other GPUs. 
	pfUINT fixMaxRaderPrimeFFT;//switch to Bluestein's algorithm for radix primes from this number. Switch may happen earlier if prime can't fit in shared memory. Default is 16384, which is bigger than most current GPU's shared memory.
	pfUINT fixMaxRaderRadixFFT;//Only perform Rader's algorithm if P-1 is decomposable as a multiplication of primes up to X (not including X).
	
	//optional zero padding control parameters: (default 0 if not stated otherwise)
	pfUINT performZeropadding[VKFFT_MAX_FFT_DIMENSIONS]; // don't read some data/perform computations if some input sequences are zeropadded for each axis (0 - off, 1 - on)
	pfUINT fft_zeropad_left[VKFFT_MAX_FFT_DIMENSIONS];//specify start boundary of zero block in the system for each axis
	pfUINT fft_zeropad_right[VKFFT_MAX_FFT_DIMENSIONS];//specify end boundary of zero block in the system for each axis
	pfUINT frequencyZeroPadding; //set to 1 if zeropadding of frequency domain, default 0 - spatial zeropadding

	//optional convolution control parameters: (default 0 if not stated otherwise)
	pfUINT performConvolution; //perform convolution in this application (0 - off, 1 - on). Disables reorderFourStep parameter
	pfUINT conjugateConvolution;//0 off, 1 - conjugation of the sequence FFT is currently done on, 2 - conjugation of the convolution kernel
	pfUINT crossPowerSpectrumNormalization;//normalize the FFT x kernel multiplication in frequency domain
	pfUINT coordinateFeatures; // C - coordinate, or dimension of features vector. In matrix convolution - size of vector
	pfUINT matrixConvolution; //if equal to 2 perform 2x2, if equal to 3 perform 3x3 matrix-vector convolution. Overrides coordinateFeatures
	pfUINT symmetricKernel; //specify if kernel in 2x2 or 3x3 matrix convolution is symmetric
	pfUINT numberKernels;// N - only used in convolution step - specify how many kernels were initialized before. Expands one input to multiple (batched) output
	pfUINT singleKernelMultipleBatches;// 0 off, 1 - perform convolution with one kernel to multiple (numberBatches) input/output. kernel can still use multiple coordinates for batching (for example if you want to have 3 kernels cycling for 9 systems). Default 0
	pfUINT kernelConvolution;// specify if this application is used to create kernel for convolution, so it has the same properties. performConvolution has to be set to 0 for kernel creation

	//register overutilization (experimental): (default 0 if not stated otherwise)
	pfUINT registerBoost; //specify if register file size is bigger than shared memory and can be used to extend it X times (on Nvidia 256KB register file can be used instead of 32KB of shared memory, set this constant to 4 to emulate 128KB of shared memory). Default 1
	pfUINT registerBoostNonPow2; //specify if register overutilization should be used on non power of 2 sequences (0 - off, 1 - on)
	pfUINT registerBoost4Step; //specify if register file overutilization should be used in big sequences (>2^14), same definition as registerBoost. Default 1

	//not used techniques:
	pfUINT devicePageSize;//in KB, the size of a page on the GPU. Setting to 0 disables local buffer split in pages
	pfUINT localPageSize;//in KB, the size to split page into if sequence spans multiple devicePageSize pages

	//automatically filled based on device info (still can be reconfigured by user):
	pfUINT computeCapabilityMajor; // CUDA/HIP compute capability of the device
	pfUINT computeCapabilityMinor; // CUDA/HIP compute capability of the device
	pfUINT maxComputeWorkGroupCount[VKFFT_MAX_FFT_DIMENSIONS]; // maxComputeWorkGroupCount from VkPhysicalDeviceLimits
	pfUINT maxComputeWorkGroupSize[VKFFT_MAX_FFT_DIMENSIONS]; // maxComputeWorkGroupCount from VkPhysicalDeviceLimits
	pfUINT maxThreadsNum; //max number of threads from VkPhysicalDeviceLimits
	pfUINT sharedMemorySizeStatic; //available for static allocation shared memory size, in bytes
	pfUINT sharedMemorySize; //available for allocation shared memory size, in bytes
	pfUINT sharedMemorySizePow2; //power of 2 which is less or equal to sharedMemorySize, in bytes
	pfUINT warpSize; //number of threads per warp/wavefront.
	pfUINT halfThreads;//Intel fix
	pfUINT allocateTempBuffer; //buffer allocated by app automatically if needed to reorder Four step algorithm. Parameter to check if it has been allocated
	pfUINT reorderFourStep; // unshuffle Four step algorithm. Requires tempbuffer allocation (0 - off, 1 - on). Default 1.
	pfINT maxCodeLength; //specify how big can be buffer used for code generation (in char). Default 4000000 chars.
	pfINT maxTempLength; //specify how big can be buffer used for intermediate string sprintfs be (in char). Default 5000 chars. If code segfaults for some reason - try increasing this number.
	pfUINT autoCustomBluesteinPaddingPattern; // default value for useCustomBluesteinPaddingPattern
	pfUINT useRaderUintLUT; // allocate additional LUT to store g_pow
	pfUINT vendorID; // vendorID 0x10DE - NVIDIA, 0x8086 - Intel, 0x1002 - AMD, etc.
#if(VKFFT_BACKEND==0)
	VkDeviceMemory tempBufferDeviceMemory;//Filled at app creation
	VkCommandBuffer* commandBuffer;//Filled at app execution
	VkMemoryBarrier memory_barrier;//Filled at app execution
#elif(VKFFT_BACKEND==1)
	cudaEvent_t* stream_event;//Filled at app creation
	pfUINT streamCounter;//Filled at app creation
	pfUINT streamID;//Filled at app creation
#elif(VKFFT_BACKEND==2)
	hipEvent_t* stream_event;//Filled at app creation
	pfUINT streamCounter;//Filled at app creation
	pfUINT streamID;//Filled at app creation
	pfINT  useStrict32BitAddress; // guarantee 32 bit addresses in bytes instead of number of elements. This results in fewer instructions generated. -1: Disable, 0: Infer based on size, 1: enable. Has no effect with useUint64.
#elif(VKFFT_BACKEND==3)
	cl_command_queue* commandQueue;
#elif(VKFFT_BACKEND==4)
	ze_command_list_handle_t* commandList;//Filled at app execution
#elif(VKFFT_BACKEND==5)
	MTL::CommandBuffer* commandBuffer;//Filled at app execution
	MTL::ComputeCommandEncoder* commandEncoder;//Filled at app execution
#endif
} VkFFTConfiguration;//parameters specified at plan creation

typedef struct {
#if(VKFFT_BACKEND==0)
	VkCommandBuffer* commandBuffer;//commandBuffer to which FFT is appended

	const VkBuffer* buffer;//pointer to array of buffers (or one buffer) used for computations
	VkBuffer* tempBuffer;//needed if reorderFourStep is enabled to transpose the array. Same sum size or bigger as buffer (can be split in multiple). Default 0. Setting to non zero value enables manual user allocation
	const VkBuffer* inputBuffer;//pointer to array of input buffers (or one buffer) used to read data from if isInputFormatted is enabled
	const VkBuffer* outputBuffer;//pointer to array of output buffers (or one buffer) used for write data to if isOutputFormatted is enabled
	const VkBuffer* kernel;//pointer to array of kernel buffers (or one buffer) used for read kernel data from if performConvolution is enabled
#elif(VKFFT_BACKEND==1)
	void* const* buffer;//pointer to device buffer used for computations
	void** tempBuffer;//needed if reorderFourStep is enabled to transpose the array. Same size as buffer. Default 0. Setting to non zero value enables manual user allocation
	void* const* inputBuffer;//pointer to device buffer used to read data from if isInputFormatted is enabled
	void* const* outputBuffer;//pointer to device buffer used to read data from if isOutputFormatted is enabled
	void* const* kernel;//pointer to device buffer used to read kernel data from if performConvolution is enabled
#elif(VKFFT_BACKEND==2)
	void* const* buffer;//pointer to device buffer used for computations
	void** tempBuffer;//needed if reorderFourStep is enabled to transpose the array. Same size as buffer. Default 0. Setting to non zero value enables manual user allocation
	void* const* inputBuffer;//pointer to device buffer used to read data from if isInputFormatted is enabled
	void* const* outputBuffer;//pointer to device buffer used to read data from if isOutputFormatted is enabled
	void* const* kernel;//pointer to device buffer used to read kernel data from if performConvolution is enabled
#elif(VKFFT_BACKEND==3)
	cl_command_queue* commandQueue;//commandBuffer to which FFT is appended

	const cl_mem* buffer;//pointer to device buffer used for computations
	cl_mem* tempBuffer;//needed if reorderFourStep is enabled to transpose the array. Same size as buffer. Default 0. Setting to non zero value enables manual user allocation
	const cl_mem* inputBuffer;//pointer to device buffer used to read data from if isInputFormatted is enabled
	const cl_mem* outputBuffer;//pointer to device buffer used to read data from if isOutputFormatted is enabled
	const cl_mem* kernel;//pointer to device buffer used to read kernel data from if performConvolution is enabled
#elif(VKFFT_BACKEND==4)
	ze_command_list_handle_t* commandList;//commandList to which FFT is appended

	void* const* buffer;//pointer to device buffer used for computations
	void** tempBuffer;//needed if reorderFourStep is enabled to transpose the array. Same size as buffer. Default 0. Setting to non zero value enables manual user allocation
	void* const* inputBuffer;//pointer to device buffer used to read data from if isInputFormatted is enabled
	void* const* outputBuffer;//pointer to device buffer used to read data from if isOutputFormatted is enabled
	void* const* kernel;//pointer to device buffer used to read kernel data from if performConvolution is enabled
#elif(VKFFT_BACKEND==5)
	MTL::CommandBuffer* commandBuffer;//commandBuffer to which FFT is appended
	MTL::ComputeCommandEncoder* commandEncoder;//encoder associated with commandBuffer

	MTL::Buffer* const* buffer;//pointer to array of buffers (or one buffer) used for computations
	MTL::Buffer** tempBuffer;//needed if reorderFourStep is enabled to transpose the array. Same sum size or bigger as buffer (can be split in multiple). Default 0. Setting to non zero value enables manual user allocation
	MTL::Buffer* const* inputBuffer;//pointer to array of input buffers (or one buffer) used to read data from if isInputFormatted is enabled
	MTL::Buffer* const* outputBuffer;//pointer to array of output buffers (or one buffer) used for write data to if isOutputFormatted is enabled
	MTL::Buffer* const* kernel;//pointer to array of kernel buffers (or one buffer) used for read kernel data from if performConvolution is enabled
#endif
	//following parameters can be specified during kernels launch, if specifyOffsetsAtLaunch parameter was enabled during the initializeVkFFT call
	pfUINT bufferOffset;//specify if VkFFT has to offset the first element position inside the buffer. In bytes. Default 0 
	pfUINT tempBufferOffset;//specify if VkFFT has to offset the first element position inside the temp buffer. In bytes. Default 0 
	pfUINT inputBufferOffset;//specify if VkFFT has to offset the first element position inside the input buffer. In bytes. Default 0 
	pfUINT outputBufferOffset;//specify if VkFFT has to offset the first element position inside the output buffer. In bytes. Default 0
	pfUINT kernelOffset;//specify if VkFFT has to offset the first element position inside the kernel. In bytes. Default 0

	//if SeparateComplexComponents parameter has been enabled for the respective buffer, user may specify the offset for the imaginary buffer (passed as second buffer in array of buffers).
	pfUINT bufferOffsetImaginary;//specify if VkFFT has to offset the first element position inside the buffer. In bytes. Default 0 
	pfUINT tempBufferOffsetImaginary;//specify if VkFFT has to offset the first element position inside the temp buffer. In bytes. Default 0 
	pfUINT inputBufferOffsetImaginary;//specify if VkFFT has to offset the first element position inside the input buffer. In bytes. Default 0 
	pfUINT outputBufferOffsetImaginary;//specify if VkFFT has to offset the first element position inside the output buffer. In bytes. Default 0
	pfUINT kernelOffsetImaginary;//specify if VkFFT has to offset the first element position inside the kernel. In bytes. Default 0
} VkFFTLaunchParams;//parameters specified at plan execution
typedef enum VkFFTResult {
	VKFFT_SUCCESS = 0,
	VKFFT_ERROR_MALLOC_FAILED = 1,
	VKFFT_ERROR_INSUFFICIENT_CODE_BUFFER = 2,
	VKFFT_ERROR_INSUFFICIENT_TEMP_BUFFER = 3,
	VKFFT_ERROR_PLAN_NOT_INITIALIZED = 4,
	VKFFT_ERROR_NULL_TEMP_PASSED = 5,
	VKFFT_ERROR_MATH_FAILED = 6,
    VKFFT_ERROR_FFTdim_GT_MAX_FFT_DIMENSIONS = 7,
	VKFFT_ERROR_NONZERO_APP_INITIALIZATION = 8,
	VKFFT_ERROR_INVALID_PHYSICAL_DEVICE = 1001,
	VKFFT_ERROR_INVALID_DEVICE = 1002,
	VKFFT_ERROR_INVALID_QUEUE = 1003,
	VKFFT_ERROR_INVALID_COMMAND_POOL = 1004,
	VKFFT_ERROR_INVALID_FENCE = 1005,
	VKFFT_ERROR_ONLY_FORWARD_FFT_INITIALIZED = 1006,
	VKFFT_ERROR_ONLY_INVERSE_FFT_INITIALIZED = 1007,
	VKFFT_ERROR_INVALID_CONTEXT = 1008,
	VKFFT_ERROR_INVALID_PLATFORM = 1009,
	VKFFT_ERROR_ENABLED_saveApplicationToString = 1010,
	VKFFT_ERROR_EMPTY_FILE = 1011,
	VKFFT_ERROR_EMPTY_FFTdim = 2001,
	VKFFT_ERROR_EMPTY_size = 2002,
	VKFFT_ERROR_EMPTY_bufferSize = 2003,
	VKFFT_ERROR_EMPTY_buffer = 2004,
	VKFFT_ERROR_EMPTY_tempBufferSize = 2005,
	VKFFT_ERROR_EMPTY_tempBuffer = 2006,
	VKFFT_ERROR_EMPTY_inputBufferSize = 2007,
	VKFFT_ERROR_EMPTY_inputBuffer = 2008,
	VKFFT_ERROR_EMPTY_outputBufferSize = 2009,
	VKFFT_ERROR_EMPTY_outputBuffer = 2010,
	VKFFT_ERROR_EMPTY_kernelSize = 2011,
	VKFFT_ERROR_EMPTY_kernel = 2012,
	VKFFT_ERROR_EMPTY_applicationString = 2013,
	VKFFT_ERROR_EMPTY_useCustomBluesteinPaddingPattern_arrays = 2014,
	VKFFT_ERROR_EMPTY_app = 2015,
	VKFFT_ERROR_INVALID_user_tempBuffer_too_small = 2016,
	VKFFT_ERROR_UNSUPPORTED_RADIX = 3001,
	VKFFT_ERROR_UNSUPPORTED_FFT_LENGTH = 3002,
	VKFFT_ERROR_UNSUPPORTED_FFT_LENGTH_R2C = 3003,
	VKFFT_ERROR_UNSUPPORTED_FFT_LENGTH_R2R = 3004,
	VKFFT_ERROR_UNSUPPORTED_FFT_OMIT = 3005,
	VKFFT_ERROR_FAILED_TO_ALLOCATE = 4001,
	VKFFT_ERROR_FAILED_TO_MAP_MEMORY = 4002,
	VKFFT_ERROR_FAILED_TO_ALLOCATE_COMMAND_BUFFERS = 4003,
	VKFFT_ERROR_FAILED_TO_BEGIN_COMMAND_BUFFER = 4004,
	VKFFT_ERROR_FAILED_TO_END_COMMAND_BUFFER = 4005,
	VKFFT_ERROR_FAILED_TO_SUBMIT_QUEUE = 4006,
	VKFFT_ERROR_FAILED_TO_WAIT_FOR_FENCES = 4007,
	VKFFT_ERROR_FAILED_TO_RESET_FENCES = 4008,
	VKFFT_ERROR_FAILED_TO_CREATE_DESCRIPTOR_POOL = 4009,
	VKFFT_ERROR_FAILED_TO_CREATE_DESCRIPTOR_SET_LAYOUT = 4010,
	VKFFT_ERROR_FAILED_TO_ALLOCATE_DESCRIPTOR_SETS = 4011,
	VKFFT_ERROR_FAILED_TO_CREATE_PIPELINE_LAYOUT = 4012,
	VKFFT_ERROR_FAILED_SHADER_PREPROCESS = 4013,
	VKFFT_ERROR_FAILED_SHADER_PARSE = 4014,
	VKFFT_ERROR_FAILED_SHADER_LINK = 4015,
	VKFFT_ERROR_FAILED_SPIRV_GENERATE = 4016,
	VKFFT_ERROR_FAILED_TO_CREATE_SHADER_MODULE = 4017,
	VKFFT_ERROR_FAILED_TO_CREATE_INSTANCE = 4018,
	VKFFT_ERROR_FAILED_TO_SETUP_DEBUG_MESSENGER = 4019,
	VKFFT_ERROR_FAILED_TO_FIND_PHYSICAL_DEVICE = 4020,
	VKFFT_ERROR_FAILED_TO_CREATE_DEVICE = 4021,
	VKFFT_ERROR_FAILED_TO_CREATE_FENCE = 4022,
	VKFFT_ERROR_FAILED_TO_CREATE_COMMAND_POOL = 4023,
	VKFFT_ERROR_FAILED_TO_CREATE_BUFFER = 4024,
	VKFFT_ERROR_FAILED_TO_ALLOCATE_MEMORY = 4025,
	VKFFT_ERROR_FAILED_TO_BIND_BUFFER_MEMORY = 4026,
	VKFFT_ERROR_FAILED_TO_FIND_MEMORY = 4027,
	VKFFT_ERROR_FAILED_TO_SYNCHRONIZE = 4028,
	VKFFT_ERROR_FAILED_TO_COPY = 4029,
	VKFFT_ERROR_FAILED_TO_CREATE_PROGRAM = 4030,
	VKFFT_ERROR_FAILED_TO_COMPILE_PROGRAM = 4031,
	VKFFT_ERROR_FAILED_TO_GET_CODE_SIZE = 4032,
	VKFFT_ERROR_FAILED_TO_GET_CODE = 4033,
	VKFFT_ERROR_FAILED_TO_DESTROY_PROGRAM = 4034,
	VKFFT_ERROR_FAILED_TO_LOAD_MODULE = 4035,
	VKFFT_ERROR_FAILED_TO_GET_FUNCTION = 4036,
	VKFFT_ERROR_FAILED_TO_SET_DYNAMIC_SHARED_MEMORY = 4037,
	VKFFT_ERROR_FAILED_TO_MODULE_GET_GLOBAL = 4038,
	VKFFT_ERROR_FAILED_TO_LAUNCH_KERNEL = 4039,
	VKFFT_ERROR_FAILED_TO_EVENT_RECORD = 4040,
	VKFFT_ERROR_FAILED_TO_ADD_NAME_EXPRESSION = 4041,
	VKFFT_ERROR_FAILED_TO_INITIALIZE = 4042,
	VKFFT_ERROR_FAILED_TO_SET_DEVICE_ID = 4043,
	VKFFT_ERROR_FAILED_TO_GET_DEVICE = 4044,
	VKFFT_ERROR_FAILED_TO_CREATE_CONTEXT = 4045,
	VKFFT_ERROR_FAILED_TO_CREATE_PIPELINE = 4046,
	VKFFT_ERROR_FAILED_TO_SET_KERNEL_ARG = 4047,
	VKFFT_ERROR_FAILED_TO_CREATE_COMMAND_QUEUE = 4048,
	VKFFT_ERROR_FAILED_TO_RELEASE_COMMAND_QUEUE = 4049,
	VKFFT_ERROR_FAILED_TO_ENUMERATE_DEVICES = 4050,
	VKFFT_ERROR_FAILED_TO_GET_ATTRIBUTE = 4051,
	VKFFT_ERROR_FAILED_TO_CREATE_EVENT = 4052,
	VKFFT_ERROR_FAILED_TO_CREATE_COMMAND_LIST = 4053,
	VKFFT_ERROR_FAILED_TO_DESTROY_COMMAND_LIST = 4054,
	VKFFT_ERROR_FAILED_TO_SUBMIT_BARRIER = 4055
} VkFFTResult;

static inline const char* getVkFFTErrorString(VkFFTResult result)
{
	switch (result)
	{
	case VKFFT_SUCCESS:
		return "VKFFT_SUCCESS";
	case VKFFT_ERROR_MALLOC_FAILED:
		return "VKFFT_ERROR_MALLOC_FAILED";
	case VKFFT_ERROR_INSUFFICIENT_CODE_BUFFER:
		return "VKFFT_ERROR_INSUFFICIENT_CODE_BUFFER";
	case VKFFT_ERROR_INSUFFICIENT_TEMP_BUFFER:
		return "VKFFT_ERROR_INSUFFICIENT_TEMP_BUFFER";
	case VKFFT_ERROR_PLAN_NOT_INITIALIZED:
		return "VKFFT_ERROR_PLAN_NOT_INITIALIZED";
	case VKFFT_ERROR_NULL_TEMP_PASSED:
		return "VKFFT_ERROR_NULL_TEMP_PASSED";
	case VKFFT_ERROR_MATH_FAILED:
		return "VKFFT_ERROR_MATH_FAILED";
    case VKFFT_ERROR_FFTdim_GT_MAX_FFT_DIMENSIONS:
        return "VKFFT_ERROR_FFTdim_GT_MAX_FFT_DIMENSIONS";
    case VKFFT_ERROR_NONZERO_APP_INITIALIZATION:
    	return "VKFFT_ERROR_NONZERO_APP_INITIALIZATION";
	case VKFFT_ERROR_INVALID_PHYSICAL_DEVICE:
		return "VKFFT_ERROR_INVALID_PHYSICAL_DEVICE";
	case VKFFT_ERROR_INVALID_DEVICE:
		return "VKFFT_ERROR_INVALID_DEVICE";
	case VKFFT_ERROR_INVALID_QUEUE:
		return "VKFFT_ERROR_INVALID_QUEUE";
	case VKFFT_ERROR_INVALID_COMMAND_POOL:
		return "VKFFT_ERROR_INVALID_COMMAND_POOL";
	case VKFFT_ERROR_INVALID_FENCE:
		return "VKFFT_ERROR_INVALID_FENCE";
	case VKFFT_ERROR_ONLY_FORWARD_FFT_INITIALIZED:
		return "VKFFT_ERROR_ONLY_FORWARD_FFT_INITIALIZED";
	case VKFFT_ERROR_ONLY_INVERSE_FFT_INITIALIZED:
		return "VKFFT_ERROR_ONLY_INVERSE_FFT_INITIALIZED";
	case VKFFT_ERROR_INVALID_CONTEXT:
		return "VKFFT_ERROR_INVALID_CONTEXT";
	case VKFFT_ERROR_INVALID_PLATFORM:
		return "VKFFT_ERROR_INVALID_PLATFORM";
	case VKFFT_ERROR_ENABLED_saveApplicationToString:
		return "VKFFT_ERROR_ENABLED_saveApplicationToString";
	case VKFFT_ERROR_EMPTY_FILE:
		return "VKFFT_ERROR_EMPTY_FILE";
	case VKFFT_ERROR_EMPTY_FFTdim:
		return "VKFFT_ERROR_EMPTY_FFTdim";
	case VKFFT_ERROR_EMPTY_size:
		return "VKFFT_ERROR_EMPTY_size";
	case VKFFT_ERROR_EMPTY_bufferSize:
		return "VKFFT_ERROR_EMPTY_bufferSize";
	case VKFFT_ERROR_EMPTY_buffer:
		return "VKFFT_ERROR_EMPTY_buffer";
	case VKFFT_ERROR_EMPTY_tempBufferSize:
		return "VKFFT_ERROR_EMPTY_tempBufferSize";
	case VKFFT_ERROR_EMPTY_tempBuffer:
		return "VKFFT_ERROR_EMPTY_tempBuffer";
	case VKFFT_ERROR_EMPTY_inputBufferSize:
		return "VKFFT_ERROR_EMPTY_inputBufferSize";
	case VKFFT_ERROR_EMPTY_inputBuffer:
		return "VKFFT_ERROR_EMPTY_inputBuffer";
	case VKFFT_ERROR_EMPTY_outputBufferSize:
		return "VKFFT_ERROR_EMPTY_outputBufferSize";
	case VKFFT_ERROR_EMPTY_outputBuffer:
		return "VKFFT_ERROR_EMPTY_outputBuffer";
	case VKFFT_ERROR_EMPTY_kernelSize:
		return "VKFFT_ERROR_EMPTY_kernelSize";
	case VKFFT_ERROR_EMPTY_kernel:
		return "VKFFT_ERROR_EMPTY_kernel";
	case VKFFT_ERROR_EMPTY_applicationString:
		return "VKFFT_ERROR_EMPTY_applicationString";
	case VKFFT_ERROR_EMPTY_useCustomBluesteinPaddingPattern_arrays:
		return "VKFFT_ERROR_EMPTY_useCustomBluesteinPaddingPattern_arrays";
	case VKFFT_ERROR_EMPTY_app:
		return "VKFFT_ERROR_EMPTY_app";
	case VKFFT_ERROR_INVALID_user_tempBuffer_too_small:
		return "VKFFT_ERROR_INVALID_user_tempBuffer_too_small";
	case VKFFT_ERROR_UNSUPPORTED_RADIX:
		return "VKFFT_ERROR_UNSUPPORTED_RADIX";
	case VKFFT_ERROR_UNSUPPORTED_FFT_LENGTH:
		return "VKFFT_ERROR_UNSUPPORTED_FFT_LENGTH";
	case VKFFT_ERROR_UNSUPPORTED_FFT_LENGTH_R2C:
		return "VKFFT_ERROR_UNSUPPORTED_FFT_LENGTH_R2C";
	case VKFFT_ERROR_UNSUPPORTED_FFT_LENGTH_R2R:
		return "VKFFT_ERROR_UNSUPPORTED_FFT_LENGTH_R2R";
	case VKFFT_ERROR_UNSUPPORTED_FFT_OMIT:
		return "VKFFT_ERROR_UNSUPPORTED_FFT_OMIT";
	case VKFFT_ERROR_FAILED_TO_ALLOCATE:
		return "VKFFT_ERROR_FAILED_TO_ALLOCATE";
	case VKFFT_ERROR_FAILED_TO_MAP_MEMORY:
		return "VKFFT_ERROR_FAILED_TO_MAP_MEMORY";
	case VKFFT_ERROR_FAILED_TO_ALLOCATE_COMMAND_BUFFERS:
		return "VKFFT_ERROR_FAILED_TO_ALLOCATE_COMMAND_BUFFERS";
	case VKFFT_ERROR_FAILED_TO_BEGIN_COMMAND_BUFFER:
		return "VKFFT_ERROR_FAILED_TO_BEGIN_COMMAND_BUFFER";
	case VKFFT_ERROR_FAILED_TO_END_COMMAND_BUFFER:
		return "VKFFT_ERROR_FAILED_TO_END_COMMAND_BUFFER";
	case VKFFT_ERROR_FAILED_TO_SUBMIT_QUEUE:
		return "VKFFT_ERROR_FAILED_TO_SUBMIT_QUEUE";
	case VKFFT_ERROR_FAILED_TO_WAIT_FOR_FENCES:
		return "VKFFT_ERROR_FAILED_TO_WAIT_FOR_FENCES";
	case VKFFT_ERROR_FAILED_TO_RESET_FENCES:
		return "VKFFT_ERROR_FAILED_TO_RESET_FENCES";
	case VKFFT_ERROR_FAILED_TO_CREATE_DESCRIPTOR_POOL:
		return "VKFFT_ERROR_FAILED_TO_CREATE_DESCRIPTOR_POOL";
	case VKFFT_ERROR_FAILED_TO_CREATE_DESCRIPTOR_SET_LAYOUT:
		return "VKFFT_ERROR_FAILED_TO_CREATE_DESCRIPTOR_SET_LAYOUT";
	case VKFFT_ERROR_FAILED_TO_ALLOCATE_DESCRIPTOR_SETS:
		return "VKFFT_ERROR_FAILED_TO_ALLOCATE_DESCRIPTOR_SETS";
	case VKFFT_ERROR_FAILED_TO_CREATE_PIPELINE_LAYOUT:
		return "VKFFT_ERROR_FAILED_TO_CREATE_PIPELINE_LAYOUT";
	case VKFFT_ERROR_FAILED_SHADER_PREPROCESS:
		return "VKFFT_ERROR_FAILED_SHADER_PREPROCESS";
	case VKFFT_ERROR_FAILED_SHADER_PARSE:
		return "VKFFT_ERROR_FAILED_SHADER_PARSE";
	case VKFFT_ERROR_FAILED_SHADER_LINK:
		return "VKFFT_ERROR_FAILED_SHADER_LINK";
	case VKFFT_ERROR_FAILED_SPIRV_GENERATE:
		return "VKFFT_ERROR_FAILED_SPIRV_GENERATE";
	case VKFFT_ERROR_FAILED_TO_CREATE_SHADER_MODULE:
		return "VKFFT_ERROR_FAILED_TO_CREATE_SHADER_MODULE";
	case VKFFT_ERROR_FAILED_TO_CREATE_INSTANCE:
		return "VKFFT_ERROR_FAILED_TO_CREATE_INSTANCE";
	case VKFFT_ERROR_FAILED_TO_SETUP_DEBUG_MESSENGER:
		return "VKFFT_ERROR_FAILED_TO_SETUP_DEBUG_MESSENGER";
	case VKFFT_ERROR_FAILED_TO_FIND_PHYSICAL_DEVICE:
		return "VKFFT_ERROR_FAILED_TO_FIND_PHYSICAL_DEVICE";
	case VKFFT_ERROR_FAILED_TO_CREATE_DEVICE:
		return "VKFFT_ERROR_FAILED_TO_CREATE_DEVICE";
	case VKFFT_ERROR_FAILED_TO_CREATE_FENCE:
		return "VKFFT_ERROR_FAILED_TO_CREATE_FENCE";
	case VKFFT_ERROR_FAILED_TO_CREATE_COMMAND_POOL:
		return "VKFFT_ERROR_FAILED_TO_CREATE_COMMAND_POOL";
	case VKFFT_ERROR_FAILED_TO_CREATE_BUFFER:
		return "VKFFT_ERROR_FAILED_TO_CREATE_BUFFER";
	case VKFFT_ERROR_FAILED_TO_ALLOCATE_MEMORY:
		return "VKFFT_ERROR_FAILED_TO_ALLOCATE_MEMORY";
	case VKFFT_ERROR_FAILED_TO_BIND_BUFFER_MEMORY:
		return "VKFFT_ERROR_FAILED_TO_BIND_BUFFER_MEMORY";
	case VKFFT_ERROR_FAILED_TO_FIND_MEMORY:
		return "VKFFT_ERROR_FAILED_TO_FIND_MEMORY";
	case VKFFT_ERROR_FAILED_TO_SYNCHRONIZE:
		return "VKFFT_ERROR_FAILED_TO_SYNCHRONIZE";
	case VKFFT_ERROR_FAILED_TO_COPY:
		return "VKFFT_ERROR_FAILED_TO_COPY";
	case VKFFT_ERROR_FAILED_TO_CREATE_PROGRAM:
		return "VKFFT_ERROR_FAILED_TO_CREATE_PROGRAM";
	case VKFFT_ERROR_FAILED_TO_COMPILE_PROGRAM:
		return "VKFFT_ERROR_FAILED_TO_COMPILE_PROGRAM";
	case VKFFT_ERROR_FAILED_TO_GET_CODE_SIZE:
		return "VKFFT_ERROR_FAILED_TO_GET_CODE_SIZE";
	case VKFFT_ERROR_FAILED_TO_GET_CODE:
		return "VKFFT_ERROR_FAILED_TO_GET_CODE";
	case VKFFT_ERROR_FAILED_TO_DESTROY_PROGRAM:
		return "VKFFT_ERROR_FAILED_TO_DESTROY_PROGRAM";
	case VKFFT_ERROR_FAILED_TO_LOAD_MODULE:
		return "VKFFT_ERROR_FAILED_TO_LOAD_MODULE";
	case VKFFT_ERROR_FAILED_TO_GET_FUNCTION:
		return "VKFFT_ERROR_FAILED_TO_GET_FUNCTION";
	case VKFFT_ERROR_FAILED_TO_SET_DYNAMIC_SHARED_MEMORY:
		return "VKFFT_ERROR_FAILED_TO_SET_DYNAMIC_SHARED_MEMORY";
	case VKFFT_ERROR_FAILED_TO_MODULE_GET_GLOBAL:
		return "VKFFT_ERROR_FAILED_TO_MODULE_GET_GLOBAL";
	case VKFFT_ERROR_FAILED_TO_LAUNCH_KERNEL:
		return "VKFFT_ERROR_FAILED_TO_LAUNCH_KERNEL";
	case VKFFT_ERROR_FAILED_TO_EVENT_RECORD:
		return "VKFFT_ERROR_FAILED_TO_EVENT_RECORD";
	case VKFFT_ERROR_FAILED_TO_ADD_NAME_EXPRESSION:
		return "VKFFT_ERROR_FAILED_TO_ADD_NAME_EXPRESSION";
	case VKFFT_ERROR_FAILED_TO_INITIALIZE:
		return "VKFFT_ERROR_FAILED_TO_INITIALIZE";
	case VKFFT_ERROR_FAILED_TO_SET_DEVICE_ID:
		return "VKFFT_ERROR_FAILED_TO_SET_DEVICE_ID";
	case VKFFT_ERROR_FAILED_TO_GET_DEVICE:
		return "VKFFT_ERROR_FAILED_TO_GET_DEVICE";
	case VKFFT_ERROR_FAILED_TO_CREATE_CONTEXT:
		return "VKFFT_ERROR_FAILED_TO_CREATE_CONTEXT";
	case VKFFT_ERROR_FAILED_TO_CREATE_PIPELINE:
		return "VKFFT_ERROR_FAILED_TO_CREATE_PIPELINE";
	case VKFFT_ERROR_FAILED_TO_SET_KERNEL_ARG:
		return "VKFFT_ERROR_FAILED_TO_SET_KERNEL_ARG";
	case VKFFT_ERROR_FAILED_TO_CREATE_COMMAND_QUEUE:
		return "VKFFT_ERROR_FAILED_TO_CREATE_COMMAND_QUEUE";
	case VKFFT_ERROR_FAILED_TO_RELEASE_COMMAND_QUEUE:
		return "VKFFT_ERROR_FAILED_TO_RELEASE_COMMAND_QUEUE";
	case VKFFT_ERROR_FAILED_TO_ENUMERATE_DEVICES:
		return "VKFFT_ERROR_FAILED_TO_ENUMERATE_DEVICES";
	case VKFFT_ERROR_FAILED_TO_GET_ATTRIBUTE:
		return "VKFFT_ERROR_FAILED_TO_GET_ATTRIBUTE";
	case VKFFT_ERROR_FAILED_TO_CREATE_EVENT:
		return "VKFFT_ERROR_FAILED_TO_CREATE_EVENT";
	case VKFFT_ERROR_FAILED_TO_CREATE_COMMAND_LIST:
		return "VKFFT_ERROR_FAILED_TO_CREATE_COMMAND_LIST";
	case VKFFT_ERROR_FAILED_TO_DESTROY_COMMAND_LIST:
		return "VKFFT_ERROR_FAILED_TO_DESTROY_COMMAND_LIST";
	case VKFFT_ERROR_FAILED_TO_SUBMIT_BARRIER:
		return "VKFFT_ERROR_FAILED_TO_SUBMIT_BARRIER";
	}
	return "Unknown VkFFT error";
}


typedef struct VkFFTRaderContainer VkFFTRaderContainer;

struct VkFFTRaderContainer {
	int prime;
	int generator;
	int multiplier;
	int inline_rader_g_pow;
	int raderUintLUToffset;

	int type; //0 - FFT, 1 - Direct multiplication

	int raderRegisters;
	int rader_min_registers;

	//Direct multiplication parameters

	//FFT parameters
	int registers_per_thread;
	int min_registers_per_thread;
	int loc_multipliers[68];
	int registers_per_thread_per_radix[68];
	int stageRadix[20];
	int numStages;
	int numSubPrimes;
	int stage_rader_generator[20];
	int containerFFTDim;
	int containerFFTNum;
	int subLogicalGroupSizeMax;//how many threads are needed per Rader transform
	pfINT RaderKernelOffsetLUT;
	pfINT RaderRadixOffsetLUT;
	pfINT RaderRadixOffsetLUTiFFT;
	PfContainer g_powConstantStruct;
	PfContainer r_rader_kernelConstantStruct;
	PfContainer i_rader_kernelConstantStruct;
	void* raderFFTkernel;

	struct VkFFTRaderContainer* container;
};

typedef struct {
	VkFFTResult res;
	pfLD double_PI;
    int numFFTdims;
	PfContainer size[VKFFT_MAX_FFT_DIMENSIONS];
	PfContainer localSize[3];
	int numSubgroups;
	PfContainer sourceFFTSize;
	PfContainer fftDim;
	int precision;
	int inverse;
	int actualInverse;
	int inverseBluestein;
	int zeropad[2];
	int zeropadBluestein[2];
	int axis_id;
	int axis_upload_id;
	int numAxisUploads;
	int registers_per_thread;
	int registers_per_thread_per_radix[68];
	int min_registers_per_thread;
	int maxNonPow2Radix;
	int usedLocRegs;
	int readToRegisters;
	int writeFromRegisters;
	int LUT;
	int LUT_4step;
	int raderUintLUT;
	int useCoalescedLUTUploadToSM;
	int useBluesteinFFT;
	int reverseBluesteinMultiUpload;
	int BluesteinConvolutionStep;
	int BluesteinPreMultiplication;
	int BluesteinPostMultiplication;
	PfContainer startDCT3LUT;
	PfContainer startDCT4LUT;
	int performR2C;
	int performR2CmultiUpload;
	int performR2RmultiUpload;
	int performDCT;
	int performDST; 
	int performBandwidthBoost;
	int frequencyZeropadding;
	int performZeropaddingFull[VKFFT_MAX_FFT_DIMENSIONS]; // don't do read/write if full sequence is omitted
	int performZeropaddingInput[VKFFT_MAX_FFT_DIMENSIONS]; // don't read if input is zeropadded (0 - off, 1 - on)
	int performZeropaddingOutput[VKFFT_MAX_FFT_DIMENSIONS]; // don't write if output is zeropadded (0 - off, 1 - on)
	PfContainer fft_zeropad_left_full[VKFFT_MAX_FFT_DIMENSIONS];
	PfContainer fft_zeropad_left_read[VKFFT_MAX_FFT_DIMENSIONS];
	PfContainer fft_zeropad_left_write[VKFFT_MAX_FFT_DIMENSIONS];
	PfContainer fft_zeropad_right_full[VKFFT_MAX_FFT_DIMENSIONS];
	PfContainer fft_zeropad_right_read[VKFFT_MAX_FFT_DIMENSIONS];
	PfContainer fft_zeropad_right_write[VKFFT_MAX_FFT_DIMENSIONS];
	PfContainer fft_zeropad_Bluestein_left_read[VKFFT_MAX_FFT_DIMENSIONS];
	PfContainer fft_zeropad_Bluestein_left_write[VKFFT_MAX_FFT_DIMENSIONS];
	PfContainer fft_zeropad_Bluestein_right_read[VKFFT_MAX_FFT_DIMENSIONS];
	PfContainer fft_zeropad_Bluestein_right_write[VKFFT_MAX_FFT_DIMENSIONS];
	PfContainer inputStride[VKFFT_MAX_FFT_DIMENSIONS+2];
	PfContainer outputStride[VKFFT_MAX_FFT_DIMENSIONS+2];
	pfUINT inputBufferNum;
	pfUINT outputBufferNum;
	pfUINT kernelNum;
	PfContainer fft_dim_full;
	PfContainer stageStartSize;
	PfContainer firstStageStartSize; // innermost batching dimension
	PfContainer fft_dim_x;
	PfContainer dispatchZactualFFTSize;
	int numStages;
	int stageRadix[33];
	PfContainer inputOffset;
	PfContainer kernelOffset;
	PfContainer outputOffset;
	PfContainer inputOffsetImaginary;
	PfContainer kernelOffsetImaginary;
	PfContainer outputOffsetImaginary;
	int inputBufferSeparateComplexComponents;
	int outputBufferSeparateComplexComponents;
	int kernelSeparateComplexComponents;

	int reorderFourStep; // 1 - old (one transpose, used in multiupload R2C/R2R with 3 uploads), 2 - new (transpose at each upload, needs bufferSize = tempBufferSize), 3 - same as 1 but with different write pattern (no shared memory transposition)
	int disableTransposeSharedReorderFourStepForWrite;
	int storeSharedComplexComponentsSeparately;

	int optimizePow2StridesTempBuffer;
	pfUINT inStridePadTempBuffer;
	pfUINT outStridePadTempBuffer;

	int tempBufferInput;
	int tempBufferOutput;

	int pushConstantsStructSize;
	int performWorkGroupShift[VKFFT_MAX_FFT_DIMENSIONS];
	int performPostCompilationInputOffset;
	int performPostCompilationOutputOffset;
	int performPostCompilationKernelOffset;
	pfUINT inputBufferBlockNum;
	pfUINT inputBufferBlockSize;
	pfUINT outputBufferBlockNum;
	pfUINT outputBufferBlockSize;
	pfUINT kernelBlockNum;
	pfUINT kernelBlockSize;
	int numCoordinates;
	int matrixConvolution; //if equal to 2 perform 2x2, if equal to 3 perform 3x3 matrix-vector convolution. Overrides coordinateFeatures
	int singleKernelMultipleBatches;
	PfContainer numBatches;
	PfContainer numKernels;
	int conjugateConvolution;
	int crossPowerSpectrumNormalization;
	PfContainer usedSharedMemory;
	int sharedMemSize;
	int sharedMemSizePow2;
	int normalize;
	int complexSize;
	int inputNumberByteSize;
	int outputNumberByteSize;
	int kernelNumberByteSize;
	int maxStageSumLUT;
	
	int swapComputeWorkGroupID;
	int convolutionStep;
	int symmetricKernel;
	int supportAxis;
	int cacheShuffle;
	int registerBoost;
	int warpSize;
	int numSharedBanks;
	int resolveBankConflictFirstStages;
	PfContainer sharedStrideBankConflictFirstStages;
	PfContainer sharedStrideReadWriteConflict;
	PfContainer sharedStride4StepLastAxisConflict;

	PfContainer sharedStrideRaderFFT;
	PfContainer sharedShiftRaderFFT;

	PfContainer maxSharedStride;
	PfContainer maxSingleSizeStrided;
	int axisSwapped;
	int stridedSharedLayout;
	int mergeSequencesR2C;
	int forceCallbackVersionRealTransforms;

	int numBuffersBound[10];
	int convolutionBindingID;
	int LUTBindingID;
	int BluesteinConvolutionBindingID;
	int BluesteinMultiplicationBindingID;

	int useRader;
	int numRaderPrimes;
	int minRaderFFTThreadNum;
	VkFFTRaderContainer* raderContainer;
	VkFFTRaderContainer* currentRaderContainer;
	int RaderUintLUTBindingID;

	int useRaderMult;
	PfContainer additionalRaderSharedSize;
	PfContainer RaderKernelOffsetShared[33];
	PfContainer RaderKernelOffsetLUT[33];
	int rader_generator[33];
	int fixMinRaderPrimeMult;//start Rader algorithm for primes from this number
	int fixMaxRaderPrimeMult;//switch from Rader to Bluestein algorithm for primes from this number
	int fixMinRaderPrimeFFT;//start Rader algorithm for primes from this number
	int fixMaxRaderPrimeFFT;//switch from Rader to Bluestein algorithm for primes from this number

	int inline_rader_g_pow;
	int inline_rader_kernel;

	int raderRegisters;
	int rader_min_registers;

	int useRaderFFT;

	int performOffsetUpdate;
	int performBufferSetUpdate;
	int useUint64;
#if(VKFFT_BACKEND==2)
	pfINT  useStrict32BitAddress;
#endif
	int disableSetLocale;

	PfContainer* regIDs;
	PfContainer* regIDs_copy; //only for convolutions
	PfContainer* temp_conv; //only for convolutions
	PfContainer* disableThreadsStart;
	PfContainer* disableThreadsEnd;
	PfContainer sdataID;
	PfContainer inoutID;
	PfContainer inoutID2;
	PfContainer inoutID_x;
	PfContainer inoutID_y;
	PfContainer combinedID;
	PfContainer LUTId;
	PfContainer raderIDx;
	PfContainer raderIDx2;
	PfContainer offsetImaginaryShared;
	PfContainer gl_LocalInvocationID_x;
	PfContainer gl_LocalInvocationID_y;
	PfContainer gl_LocalInvocationID_z;
	PfContainer gl_GlobalInvocationID_x;
	PfContainer gl_GlobalInvocationID_y;
	PfContainer gl_GlobalInvocationID_z;
	PfContainer gl_SubgroupInvocationID;
	PfContainer gl_SubgroupID;
	PfContainer tshuffle;
	PfContainer sharedStride;
	PfContainer gl_WorkGroupSize_x;
	PfContainer gl_WorkGroupSize_y;
	PfContainer gl_WorkGroupSize_z;

	PfContainer halfDef;
	PfContainer floatDef;
	PfContainer doubleDef;
	PfContainer quadDef;

	PfContainer half2Def;
	PfContainer float2Def;
	PfContainer double2Def;
	PfContainer quad2Def;

	PfContainer halfLiteral;
	PfContainer floatLiteral;
	PfContainer doubleLiteral;

	PfContainer intDef;
	PfContainer uintDef;

	PfContainer int64Def;
	PfContainer uint64Def;

	PfContainer constDef;

	PfContainer functionDef;

	PfContainer gl_WorkGroupID_x;
	PfContainer gl_WorkGroupID_y;
	PfContainer gl_WorkGroupID_z;

	PfContainer workGroupShiftX;
	PfContainer workGroupShiftY;
	PfContainer workGroupShiftZ;

	PfContainer shiftX;
	PfContainer shiftY;
	PfContainer shiftZ;

	int useDisableThreads;
	PfContainer disableThreads;

	PfContainer tempReg;
	
	PfContainer coordinate;
	PfContainer batchID;
	PfContainer stageInvocationID;
	PfContainer blockInvocationID;
	PfContainer temp;
	PfContainer temp2;
	PfContainer tempInt;
	PfContainer tempInt2;
	PfContainer tempFloat;

	PfContainer tempQuad;
	PfContainer tempQuad2;
	PfContainer tempQuad3;
	PfContainer tempIntQuad;

	PfContainer w;
	PfContainer iw;
	PfContainer angle;
	PfContainer mult;
	PfContainer x0[68];
	PfContainer locID[68];
	char* code0;
	char* tempStr;
	pfINT tempLen;
	pfINT currentLen;
	pfINT currentTempLen;
	pfINT maxCodeLength;
	pfINT maxTempLength;

	int dataTypeSize;
	PfContainer LFending;
	int complexDataType;

	// 0 - float, 1 - double, 2 - half
	int floatTypeCode;
	int floatTypeKernelMemoryCode;
	int floatTypeInputMemoryCode;
	int floatTypeOutputMemoryCode;

	int vecTypeCode;
	int vecTypeKernelMemoryCode;
	int vecTypeInputMemoryCode;
	int vecTypeOutputMemoryCode;

	int intTypeCode;
	int uintTypeCode;
	int uintType32Code;

	int inputMemoryCode;
	int outputMemoryCode;
	//int inputType;
	//int outputType;
	PfContainer inputsStruct;
	PfContainer outputsStruct;
	PfContainer kernelStruct;
	PfContainer sdataStruct;
	PfContainer LUTStruct;
	PfContainer BluesteinStruct;
	PfContainer BluesteinConvolutionKernelStruct;
	PfContainer g_powStruct;

	//PfContainer cosDef;
	//PfContainer sinDef;

	char* oldLocale;

	pfINT id;
} VkFFTSpecializationConstantsLayout;

typedef struct {
	char data[128];
#if(VKFFT_BACKEND == 5)
	MTL::Buffer* dataUintBuffer;
#endif
	//specify what can be in layout
	pfUINT performWorkGroupShift[VKFFT_MAX_FFT_DIMENSIONS];
	pfUINT workGroupShift[VKFFT_MAX_FFT_DIMENSIONS];

	pfUINT performPostCompilationInputOffset;
	pfUINT inputOffset;
	pfUINT inputOffsetImaginary;

	pfUINT performPostCompilationOutputOffset;
	pfUINT outputOffset;
	pfUINT outputOffsetImaginary;

	pfUINT performPostCompilationKernelOffset;
	pfUINT kernelOffset;
	pfUINT kernelOffsetImaginary;

	pfUINT structSize;
} VkFFTPushConstantsLayout;

typedef struct {
	pfUINT numBindings;
	pfUINT axisBlock[4];
	pfUINT groupedBatch;
	VkFFTSpecializationConstantsLayout specializationConstants;
	VkFFTPushConstantsLayout pushConstants;
	pfUINT updatePushConstants;
	char VkFFTFunctionName[50];
#if(VKFFT_BACKEND==0)
	const VkBuffer* inputBuffer;
	const VkBuffer* outputBuffer;
	const VkBuffer* kernel;
	VkDescriptorPool descriptorPool;
	VkDescriptorSetLayout descriptorSetLayout;
	VkDescriptorSet descriptorSet;
	VkPipelineLayout pipelineLayout;
	VkPipeline pipeline;
	VkDeviceMemory bufferLUTDeviceMemory;
	VkBuffer bufferLUT;
	VkDeviceMemory bufferRaderUintLUTDeviceMemory;
	VkBuffer bufferRaderUintLUT;
	VkDeviceMemory* bufferBluesteinDeviceMemory;
	VkDeviceMemory* bufferBluesteinFFTDeviceMemory;
	VkBuffer* bufferBluestein;
	VkBuffer* bufferBluesteinFFT;
#elif(VKFFT_BACKEND==1)
	void* const* inputBuffer;
	void* const* outputBuffer;
	void* const* kernel;
	CUmodule VkFFTModule;
	CUfunction VkFFTKernel;
	void* bufferLUT;
	void* bufferRaderUintLUT;
	CUdeviceptr consts_addr;
	void** bufferBluestein;
	void** bufferBluesteinFFT;
#elif(VKFFT_BACKEND==2)
	void* const* inputBuffer;
	void* const* outputBuffer;
	void* const* kernel;
	hipModule_t VkFFTModule;
	hipFunction_t VkFFTKernel;
	void* bufferLUT;
	void* bufferRaderUintLUT;
	hipDeviceptr_t consts_addr;
	void** bufferBluestein;
	void** bufferBluesteinFFT;
#elif(VKFFT_BACKEND==3)
	const cl_mem* inputBuffer;
	const cl_mem* outputBuffer;
	const cl_mem* kernel;
	cl_program  VkFFTProgram;
	cl_kernel VkFFTKernel;
	cl_mem bufferLUT;
	cl_mem bufferRaderUintLUT;
	cl_mem* bufferBluestein;
	cl_mem* bufferBluesteinFFT;
#elif(VKFFT_BACKEND==4)
	void* const* inputBuffer;
	void* const* outputBuffer;
	void* const* kernel;
	ze_module_handle_t VkFFTModule;
	ze_kernel_handle_t VkFFTKernel;
	void* bufferLUT;
	void* bufferRaderUintLUT;
	void** bufferBluestein;
	void** bufferBluesteinFFT;
#elif(VKFFT_BACKEND==5)
	MTL::Buffer* const* inputBuffer;
	MTL::Buffer* const* outputBuffer;
	MTL::Buffer* const* kernel;
	MTL::Library* library;
	MTL::ComputePipelineState* pipeline;
	MTL::Buffer* bufferLUT;
	MTL::Buffer* bufferRaderUintLUT;
	MTL::Buffer** bufferBluestein;
	MTL::Buffer** bufferBluesteinFFT;
#endif

	void* binary;
	pfUINT binarySize;

	pfUINT bufferLUTSize;
	pfUINT bufferRaderUintLUTSize;
	pfUINT referenceLUT;
} VkFFTAxis;

typedef struct {
	pfUINT actualFFTSizePerAxis[VKFFT_MAX_FFT_DIMENSIONS][VKFFT_MAX_FFT_DIMENSIONS];
	pfUINT numAxisUploads[VKFFT_MAX_FFT_DIMENSIONS];
	pfUINT axisSplit[VKFFT_MAX_FFT_DIMENSIONS][4];
	VkFFTAxis axes[VKFFT_MAX_FFT_DIMENSIONS][4];

	pfUINT bigSequenceEvenR2C;
	//pfUINT multiUploadR2R;
	
	pfUINT actualPerformR2CPerAxis[VKFFT_MAX_FFT_DIMENSIONS]; // automatically specified, shows if R2C is actually performed or inside FFT or as a separate step
	VkFFTAxis R2Cdecomposition;
	VkFFTAxis inverseBluesteinAxes[VKFFT_MAX_FFT_DIMENSIONS][4];
} VkFFTPlan;
typedef struct {
	VkFFTConfiguration configuration;
	VkFFTPlan* localFFTPlan;
	VkFFTPlan* localFFTPlan_inverse; //additional inverse plan

	pfUINT actualNumBatches;
	pfUINT firstAxis;
	pfUINT lastAxis;
	//Bluestein buffers reused among plans
	pfUINT useBluesteinFFT[VKFFT_MAX_FFT_DIMENSIONS];
#if(VKFFT_BACKEND==0)
	VkDeviceMemory bufferRaderUintLUTDeviceMemory[VKFFT_MAX_FFT_DIMENSIONS][4];
	VkBuffer bufferRaderUintLUT[VKFFT_MAX_FFT_DIMENSIONS][4];
	VkDeviceMemory bufferBluesteinDeviceMemory[VKFFT_MAX_FFT_DIMENSIONS];
	VkDeviceMemory bufferBluesteinFFTDeviceMemory[VKFFT_MAX_FFT_DIMENSIONS];
	VkDeviceMemory bufferBluesteinIFFTDeviceMemory[VKFFT_MAX_FFT_DIMENSIONS];
	VkBuffer bufferBluestein[VKFFT_MAX_FFT_DIMENSIONS];
	VkBuffer bufferBluesteinFFT[VKFFT_MAX_FFT_DIMENSIONS];
	VkBuffer bufferBluesteinIFFT[VKFFT_MAX_FFT_DIMENSIONS];
#elif(VKFFT_BACKEND==1)
	void* bufferRaderUintLUT[VKFFT_MAX_FFT_DIMENSIONS][4];
	void* bufferBluestein[VKFFT_MAX_FFT_DIMENSIONS];
	void* bufferBluesteinFFT[VKFFT_MAX_FFT_DIMENSIONS];
	void* bufferBluesteinIFFT[VKFFT_MAX_FFT_DIMENSIONS];
#elif(VKFFT_BACKEND==2)
	void* bufferRaderUintLUT[VKFFT_MAX_FFT_DIMENSIONS][4];
	void* bufferBluestein[VKFFT_MAX_FFT_DIMENSIONS];
	void* bufferBluesteinFFT[VKFFT_MAX_FFT_DIMENSIONS];
	void* bufferBluesteinIFFT[VKFFT_MAX_FFT_DIMENSIONS];
#elif(VKFFT_BACKEND==3)
	cl_mem bufferRaderUintLUT[VKFFT_MAX_FFT_DIMENSIONS][4];
	cl_mem bufferBluestein[VKFFT_MAX_FFT_DIMENSIONS];
	cl_mem bufferBluesteinFFT[VKFFT_MAX_FFT_DIMENSIONS];
	cl_mem bufferBluesteinIFFT[VKFFT_MAX_FFT_DIMENSIONS];
#elif(VKFFT_BACKEND==4)
	void* bufferRaderUintLUT[VKFFT_MAX_FFT_DIMENSIONS][4];
	void* bufferBluestein[VKFFT_MAX_FFT_DIMENSIONS];
	void* bufferBluesteinFFT[VKFFT_MAX_FFT_DIMENSIONS];
	void* bufferBluesteinIFFT[VKFFT_MAX_FFT_DIMENSIONS];
#elif(VKFFT_BACKEND==5)
	MTL::Buffer* bufferRaderUintLUT[VKFFT_MAX_FFT_DIMENSIONS][4];
	MTL::Buffer* bufferBluestein[VKFFT_MAX_FFT_DIMENSIONS];
	MTL::Buffer* bufferBluesteinFFT[VKFFT_MAX_FFT_DIMENSIONS];
	MTL::Buffer* bufferBluesteinIFFT[VKFFT_MAX_FFT_DIMENSIONS];
#endif
	pfUINT bufferRaderUintLUTSize[VKFFT_MAX_FFT_DIMENSIONS][4];
	pfUINT bufferBluesteinSize[VKFFT_MAX_FFT_DIMENSIONS];
	void* applicationBluesteinString[VKFFT_MAX_FFT_DIMENSIONS];
	pfUINT applicationBluesteinStringSize[VKFFT_MAX_FFT_DIMENSIONS];

	pfUINT numRaderFFTPrimes;
	pfUINT rader_primes[30];
	pfUINT rader_buffer_size[30];
	void* raderFFTkernel[30];
	pfUINT applicationStringOffsetRader;

	pfUINT currentApplicationStringPos;

	pfUINT applicationStringSize;//size of saveApplicationString in bytes
	void* saveApplicationString;//memory array(uint32_t* for Vulkan, char* for CUDA/HIP/OpenCL) through which user can access VkFFT generated binaries. (will be allocated by VkFFT, deallocated with deleteVkFFT call)
} VkFFTApplication;

#endif
