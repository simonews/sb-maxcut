// Exceptions of the sbmc libraries.
//
// Every error of the project derives from sbmc::Error, so that a caller can catch all of them at
// once. IoError: an input cannot be read or does not follow its format (for example a rudy file).
// InvalidArgument: a precondition of a function is violated (an invalid instance, spin vector,
// size or index); the function writes nothing to its outputs. GpuError (phase 08): a call of a
// GPU library failed; thrown by the macros SBMC_CUDA_CHECK, SBMC_CUBLAS_CHECK,
// SBMC_CUSPARSE_CHECK and SBMC_CUDA_CHECK_LAUNCH of the GPU code (src/gpu/check.hpp). This header
// has no CUDA type: the status of the failed call is kept as an int.
#pragma once

#include <stdexcept>
#include <string>
#include <utility>

namespace sbmc {

class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class IoError : public Error {
 public:
  using Error::Error;
};

class InvalidArgument : public Error {
 public:
  using Error::Error;
};

// A failed call of a GPU library: library() is "CUDA", "cuBLAS" or "cuSPARSE" (cuBLASLt reports
// as "cuBLAS", since it returns cublasStatus_t); code() the status as an int; name() and message()
// the name and the description of the status given by the library; expression() the checked
// expression, file() and line() where it was checked. what() is
// "<file>:<line>: <library> error <code> (<name>: <message>) in '<expression>'".
class GpuError : public Error {
 public:
  GpuError(std::string library, int code, std::string name, std::string message,
           std::string expression, std::string file, int line)
      : Error(format(library, code, name, message, expression, file, line)),
        library_(std::move(library)),
        code_(code),
        name_(std::move(name)),
        message_(std::move(message)),
        expression_(std::move(expression)),
        file_(std::move(file)),
        line_(line) {}

  const std::string& library() const noexcept { return library_; }
  int code() const noexcept { return code_; }
  const std::string& name() const noexcept { return name_; }
  const std::string& message() const noexcept { return message_; }
  const std::string& expression() const noexcept { return expression_; }
  const std::string& file() const noexcept { return file_; }
  int line() const noexcept { return line_; }

 private:
  static std::string format(const std::string& library, int code, const std::string& name,
                            const std::string& message, const std::string& expression,
                            const std::string& file, int line) {
    return file + ":" + std::to_string(line) + ": " + library + " error " + std::to_string(code) +
           " (" + name + ": " + message + ") in '" + expression + "'";
  }

  std::string library_;
  int code_;
  std::string name_;
  std::string message_;
  std::string expression_;
  std::string file_;
  int line_;
};

}  // namespace sbmc
