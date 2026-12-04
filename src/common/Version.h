#ifndef VERSION_H
#define VERSION_H
#include <iostream>
#include <string>
#include "config_platform.h"
namespace platform {
    // Answers "<command> --version" (or -v) before anything else is done, so
    // that it works in a directory without .env. Returns true if it did.
    inline bool versionRequested(int argc, char** argv)
    {
        if (argc != 2) {
            return false;
        }
        const std::string argument = argv[1];
        if (argument != "--version" && argument != "-v") {
            return false;
        }
        std::cout << platform_project_version << std::endl;
        return true;
    }
}
#endif
