#include "debug/Logger.hpp"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

int main() {
  using rage::debug::LogLevel;
  using rage::debug::Logger;

  const auto root = std::filesystem::temp_directory_path() / "rage_logger_tests";
  std::error_code ec;
  std::filesystem::remove_all(root, ec);
  const auto file = root / "nested" / "startup.log";

  Logger logger;
  std::string error;
  assert(logger.open(file, LogLevel::Info, &error));
  assert(error.empty());
  assert(logger.isOpen());
  logger.write(LogLevel::Trace, "filtered trace");
  logger.write(LogLevel::Info, "engine boot");
  logger.write(LogLevel::Warning, "missing optional asset");

  std::vector<std::thread> writers;
  for (int thread = 0; thread < 4; ++thread) {
    writers.emplace_back([&logger, thread] {
      for (int i = 0; i < 25; ++i)
        logger.write(LogLevel::Info, "worker " + std::to_string(thread) +
                                      " message " + std::to_string(i));
    });
  }
  for (auto& writer : writers) writer.join();
  logger.close();
  assert(!logger.isOpen());

  std::ifstream input(file);
  assert(input.good());
  std::string contents((std::istreambuf_iterator<char>(input)),
                       std::istreambuf_iterator<char>());
  assert(contents.find("engine boot") != std::string::npos);
  assert(contents.find("missing optional asset") != std::string::npos);
  assert(contents.find("filtered trace") == std::string::npos);
  assert(contents.find("[INFO]") != std::string::npos);
  assert(contents.find("[WARNING]") != std::string::npos);

  std::filesystem::remove_all(root, ec);
  std::cout << "RAGE logger tests passed.\n";
  return 0;
}
