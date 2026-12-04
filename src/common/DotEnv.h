#ifndef DOTENV_H
#define DOTENV_H
#include <string>
#include <map>
#include <set>
#include <vector>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <filesystem>
#include <iostream>
#include "Utils.h"

namespace platform {
    class DotEnv {
    private:
        std::map<std::string, std::string> env;
        std::map<std::string, std::vector<std::string>> valid;
        // File the configuration is read from, relative to the working directory.
        // Only b_env changes it, to check a configuration before saving it.
        static inline std::string file_name = ".env";
    public:
        static void setFile(const std::string& name) { file_name = name; }
        static const std::string& getFile() { return file_name; }
        // Keys of the configuration and their valid values ({"any"}: free text)
        static const std::map<std::string, std::vector<std::string>>& validValues()
        {
            static const std::map<std::string, std::vector<std::string>> values =
            {
                {"depth", {"any"}},
                {"discretize", {"0", "1"}},
                {"discretize_algo", {"mdlp", "mdlp3", "mdlp4", "mdlp5", "pkisqrt", "pkilog","bin3u", "bin3q", "bin4u", "bin4q", "bin5q", "bin5u", "bin6q", "bin6u", "bin7q", "bin7u", "bin8q", "bin8u", "bin9q", "bin9u", "bin10q", "bin10u"}},
                {"experiment", {"discretiz", "odte", "covid", "Test"}},
                {"fit_features", {"0", "1"}},
                {"framework", {"bulma", "bootstrap"}},
                {"ignore_nan", {"0", "1"}},
                {"leaves", {"any"}},
                {"margin", {"0.1", "0.2", "0.3"}},
                {"model", {"any"}},
                {"n_folds", {"5", "10"}},
                {"nodes", {"any"}},
                {"platform", {"any"}},
                {"stratified", {"0", "1"}},
                {"score", {"accuracy", "roc-auc-ovr"}},
                {"seeds", {"any"}},
                {"smooth_strat", {"ORIGINAL", "LAPLACE", "CESTNIK"}},
                {"source_data", {"Arff", "Tanveer", "Surcov", "CsvJSON", "Test"}},
                {"csv_json_path", {"any"}},
            };
            return values;
        }
        static bool isOptional(const std::string& key)
        {
            static const std::set<std::string> optional_keys = { "csv_json_path" };
            return optional_keys.count(key) > 0;
        }
        // Checks a value without stopping the program: returns an empty string
        // if it is valid and the reason if it is not.
        static std::string checkValue(const std::string& key, const std::string& value)
        {
            const auto& values = validValues();
            auto it = values.find(key);
            if (it == values.end()) {
                return "unknown key";
            }
            if (key == "seeds") {
                // A list of integers in brackets: [271] or [42, 123, 456]
                if (value.size() < 3 || value.front() != '[' || value.back() != ']') {
                    return "must be a list of integers in brackets, e.g. [271] or [42, 123, 456]";
                }
                for (const auto& token : split(value.substr(1, value.size() - 2), ',')) {
                    auto number = trim(token);
                    size_t start = !number.empty() && number[0] == '-' ? 1 : 0;
                    if (number.size() == start || number.size() > 9 + start
                        || !std::all_of(number.begin() + start, number.end(), [](unsigned char c) { return std::isdigit(c); })) {
                        return "must be a list of integers in brackets, e.g. [271] or [42, 123, 456]";
                    }
                }
                return "";
            }
            if (it->second.front() == "any") {
                return value.empty() && !isOptional(key) ? "must not be empty" : "";
            }
            if (std::find(it->second.begin(), it->second.end(), value) == it->second.end()) {
                std::string list, sep;
                for (const auto& item : it->second) {
                    list += sep + item;
                    sep = ", ";
                }
                return "must be one of {" + list + "}";
            }
            return "";
        }
        // Reads a configuration file without checking it: the key=value pairs
        // found, and whether the file could be opened.
        static std::pair<std::map<std::string, std::string>, bool> readFile(const std::string& name)
        {
            std::map<std::string, std::string> values;
            std::ifstream file(name);
            if (!file.is_open()) {
                return { values, false };
            }
            std::string line;
            while (std::getline(file, line)) {
                line = trim(line);
                if (line.empty() || line[0] == '#') {
                    continue;
                }
                auto pos = line.find('=');
                if (pos == std::string::npos) {
                    continue;
                }
                values[trim(line.substr(0, pos))] = trim(line.substr(pos + 1));
            }
            return { values, true };
        }
        DotEnv(bool create = false)
        {
            valid = validValues();
            if (create) {
                // For testing purposes
                std::ofstream file(file_name);
                file << "experiment=Test" << std::endl;
                file << "source_data=Test" << std::endl;
                file << "margin=0.1" << std::endl;
                file << "score=accuracy" << std::endl;
                file << "platform=um790Linux" << std::endl;
                file << "n_folds=5" << std::endl;
                file << "discretize_algo=mdlp" << std::endl;
                file << "smooth_strat=ORIGINAL" << std::endl;
                file << "stratified=0" << std::endl;
                file << "model=TAN" << std::endl;
                file << "seeds=[271]" << std::endl;
                file << "discretize=0" << std::endl;
                file << "ignore_nan=0" << std::endl;
                file << "nodes=Nodes" << std::endl;
                file << "leaves=Edges" << std::endl;
                file << "depth=States" << std::endl;
                file << "fit_features=0" << std::endl;
                file << "framework=bulma" << std::endl;
                file << "margin=0.1" << std::endl;
                file.close();
            }
            std::ifstream file(file_name);
            if (!file.is_open()) {
                std::error_code ec;
                auto cwd = std::filesystem::current_path(ec);
                std::cerr << "File " << file_name << " not found in " << (ec ? std::string("the current directory") : cwd.string()) << std::endl;
                std::cerr << "Platform reads its configuration from the directory it is run from: create it there with b_env" << std::endl;
                exit(1);
            }
            std::string line;
            while (std::getline(file, line)) {
                line = trim(line);
                if (line.empty() || line[0] == '#') {
                    continue;
                }
                std::istringstream iss(line);
                std::string key, value;
                if (std::getline(iss, key, '=') && std::getline(iss, value)) {
                    key = trim(key);
                    value = trim(value);
                    parse(key, value);
                    env[key] = value;
                }
            }
            parseEnv();
        }
        void parse(const std::string& key, const std::string& value)
        {
            if (valid.find(key) == valid.end()) {
                std::cerr << "Invalid key in .env: " << key << std::endl;
                exit(1);
            }
            if (valid[key].front() == "any") {
                return;
            }
            if (std::find(valid[key].begin(), valid[key].end(), value) == valid[key].end()) {
                std::cerr << "Invalid value in .env: " << key << " = " << value << std::endl;
                exit(1);
            }
        }
        std::vector<std::string> valid_tokens(const std::string& key)
        {
            if (valid.find(key) == valid.end()) {
                return {};
            }
            return valid.at(key);
        }
        std::string valid_values(const std::string& key)
        {
            std::string valid_values = "{", sep = "";
            if (valid.find(key) == valid.end()) {
                return "{}";
            }
            for (const auto& value : valid.at(key)) {
                valid_values += sep + value;
                sep = ", ";
            }
            return valid_values + "}";
        }
        void parseEnv()
        {
            for (auto& [key, values] : valid) {
                if (env.find(key) == env.end()) {
                    if (isOptional(key)) {
                        continue;
                    }
                    std::cerr << "Key not found in .env: " << key << ", valid values: " << valid_values(key) << std::endl;
                    exit(1);
                }
            }
        }
        std::string get(const std::string& key)
        {
            if (env.find(key) == env.end()) {
                if (isOptional(key)) {
                    return "";
                }
                std::cerr << "Key not found in .env: " << key << std::endl;
                exit(1);
            }
            return env.at(key);
        }
        std::vector<int> getSeeds()
        {
            auto seeds = std::vector<int>();
            auto seeds_str = env["seeds"];
            seeds_str = trim(seeds_str);
            seeds_str = seeds_str.substr(1, seeds_str.size() - 2);
            auto seeds_str_split = split(seeds_str, ',');
            transform(seeds_str_split.begin(), seeds_str_split.end(), back_inserter(seeds), [](const std::string& str) {
                return stoi(str);
                });
            return seeds;
        }
    };
}
#endif
