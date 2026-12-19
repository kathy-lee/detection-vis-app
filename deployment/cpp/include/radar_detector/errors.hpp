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

// The network could not be loaded or run, or returned values that are not
// finite.
class BackendError : public Error {
public:
    using Error::Error;
};

// No usable engine: none is cached and building was not allowed, or the build
// failed.
class EngineError : public Error {
public:
    using Error::Error;
};

}  // namespace radar_detector
