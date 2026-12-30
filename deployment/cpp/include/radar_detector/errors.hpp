#pragma once

#include <stdexcept>

namespace radar_detector {

// Base of every error the library throws on purpose.
class Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The bundle folder is missing, damaged, or asks for something the library
// does not support.
class BundleError : public Error {
public:
    using Error::Error;
};

// A frame handed to the detector has the wrong size or holds values that are
// not finite.
class InputError : public Error {
public:
    using Error::Error;
};

// The network cannot run as asked (an unknown precision, or the bundle has no
// model file for it), or it returned values that are not finite.
class BackendError : public Error {
public:
    using Error::Error;
};

// No usable engine: none is cached and building was not allowed, or the build
// failed. Also a failure of the GPU or its inference library while loading or
// running the network.
class EngineError : public Error {
public:
    using Error::Error;
};

}  // namespace radar_detector
