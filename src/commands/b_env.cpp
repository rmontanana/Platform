#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <unistd.h>
#include <argparse/argparse.hpp>
#include "common/Version.h"
#include "main/Models.h"
#include "main/modelRegister.h"
#include "common/Colors.h"
#include "common/Datasets.h"
#include "common/DotEnv.h"
#include "SourceData.h"
#include "common/Utils.h"
#include "config_platform.h"

/*
 * b_env: creates or checks the configuration file (.env) that every Platform
 * command reads from the directory it is run from.
 *
 *   b_env            asks every key, checks the answers and the datasets, writes .env
 *   b_env --check    checks the existing .env and the datasets; writes nothing
 *   b_env --yes      no questions: the current values, or the defaults (with --set)
 */

namespace fs = std::filesystem;
using values_t = std::map<std::string, std::string>;

struct Question {
    std::string key;
    std::string fallback;
    std::string help;
};

// The keys, in the order they are asked and written
static const std::vector<Question> questions = {
    { "platform", "", "Name of this machine, written in every result file" },
    { "experiment", "discretiz", "Kind of experiment, used in titles and bookkeeping" },
    { "source_data", "Arff", "Format of the datasets: Arff, Surcov (CSV) and Tanveer (R data) use a catalog all.txt; CsvJSON, one CSV and one <name>_metadata.json per dataset" },
    { "csv_json_path", "datasets", "Folder with the CSV and metadata files of the datasets" },
    { "model", "TAN", "Default classifier" },
    { "score", "accuracy", "Default metric" },
    { "n_folds", "5", "Default number of cross-validation folds" },
    { "stratified", "0", "Stratified folds by default (1) or not (0)" },
    { "seeds", "[271]", "Default random seeds, one cross-validation each: a list such as [271] or [42, 123, 456]" },
    { "discretize", "0", "Discretize the numeric features by default (1) or not (0)" },
    { "discretize_algo", "mdlp", "Default discretization algorithm" },
    { "smooth_strat", "ORIGINAL", "Default smoothing of the Bayesian network classifiers" },
    { "ignore_nan", "0", "Ignore missing values when loading (1) or not (0)" },
    { "fit_features", "0", "Fit with the features selected by the model (1) or not (0)" },
    { "margin", "0.1", "Margin used by some experimental classifiers" },
    { "framework", "bulma", "CSS framework of the HTML reports" },
    { "nodes", "Nodes", "Header of the first structure statistic in the reports" },
    { "leaves", "Edges", "Header of the second structure statistic in the reports" },
    { "depth", "States", "Header of the third structure statistic in the reports" },
};

static std::string hostName()
{
    char name[256] = { 0 };
    if (gethostname(name, sizeof(name) - 1) != 0 || name[0] == 0) {
        return "unknown";
    }
    std::string host = name;
    return host.substr(0, host.find('.'));
}

static bool hasFileEnding(const std::string& folder, const std::string& ending)
{
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(folder, ec)) {
        auto name = entry.path().filename().string();
        if (name.size() > ending.size() && name.compare(name.size() - ending.size(), ending.size(), ending) == 0) {
            return true;
        }
    }
    return false;
}

// Guesses the source of the datasets from what is in the working directory
static void detectSource(values_t& defaults)
{
    if (fs::exists("datasets/all.txt")) {
        defaults["source_data"] = !hasFileEnding("datasets", ".arff") && hasFileEnding("datasets", ".csv") ? "Surcov" : "Arff";
    } else if (fs::exists("data/all.txt")) {
        defaults["source_data"] = "Tanveer";
    } else {
        for (const std::string folder : { "datasets", "data" }) {
            if (hasFileEnding(folder, "_metadata.json")) {
                defaults["source_data"] = "CsvJSON";
                defaults["csv_json_path"] = folder;
                break;
            }
        }
    }
}

static bool isAsked(const std::string& key, const values_t& values)
{
    if (key != "csv_json_path") {
        return true;
    }
    auto it = values.find("source_data");
    return it != values.end() && it->second == "CsvJSON";
}

// Empty if the value is valid; the reason if it is not
static std::string problem(const std::string& key, const std::string& value, const values_t& values)
{
    auto reason = platform::DotEnv::checkValue(key, value);
    if (!reason.empty()) {
        return reason;
    }
    if (key == "model") {
        auto names = platform::Models::instance()->getNames();
        if (std::find(names.begin(), names.end(), value) == names.end()) {
            return "is not a model of this build; the models are " + platform::Models::instance()->toString();
        }
    }
    if (key == "csv_json_path" && isAsked(key, values)) {
        if (value.empty()) {
            return "is required when source_data=CsvJSON";
        }
        if (!fs::is_directory(value)) {
            return "is not a folder of the current directory";
        }
    }
    return "";
}

static std::string validList(const std::string& key)
{
    const auto& valid = platform::DotEnv::validValues().at(key);
    if (valid.front() == "any") {
        return "";
    }
    std::string list, sep;
    for (const auto& item : valid) {
        list += sep + item;
        sep = ", ";
    }
    return list;
}

// Checks that the datasets of the configuration in DotEnv::getFile() can be
// read: all of them are located and the first one (or all) is loaded.
static bool checkDatasets(const std::string& source, bool loadAll)
{
    static const std::map<std::string, std::string> endings = { { "Arff", ".arff" }, { "Surcov", ".csv" }, { "Tanveer", "_R.dat" }, { "CsvJSON", ".csv" }, { "Test", ".arff" } };
    try {
        auto datasets = platform::Datasets(false, source);
        auto names = datasets.getNames();
        std::string folder = platform::SourceData(source).getPath();
        if (source == "CsvJSON") {
            folder = platform::DotEnv().get("csv_json_path");
            if (!folder.empty() && folder.back() != '/') {
                folder += '/';
            }
        }
        if (names.empty()) {
            std::cout << Colors::RED() << "  x No datasets found in " << folder << Colors::RESET() << std::endl;
            return false;
        }
        std::vector<std::string> missing;
        for (const auto& name : names) {
            if (!fs::exists(folder + name + endings.at(source))) {
                missing.push_back(name);
            }
        }
        if (!missing.empty()) {
            std::cout << Colors::RED() << "  x " << missing.size() << " of " << names.size() << " datasets have no data file (" << folder << "<name>" << endings.at(source) << "):";
            for (const auto& name : missing) {
                std::cout << " " << name;
            }
            std::cout << Colors::RESET() << std::endl;
            return false;
        }
        std::cout << Colors::GREEN() << "  + " << names.size() << " datasets found in " << folder << Colors::RESET() << std::endl;
        bool ok = true;
        for (const auto& name : names) {
            try {
                auto& dataset = datasets.getDataset(name);
                dataset.load();
                std::cout << Colors::GREEN() << "  + " << name << " loaded: " << dataset.getNSamples() << " samples, " << dataset.getNFeatures()
                    << " features, " << dataset.getNClasses() << " classes" << Colors::RESET() << std::endl;
            }
            catch (const std::exception& e) {
                std::cout << Colors::RED() << "  x " << name << " could not be loaded: " << e.what() << Colors::RESET() << std::endl;
                ok = false;
            }
            if (!loadAll) {
                break;
            }
        }
        return ok;
    }
    catch (const std::exception& e) {
        std::cout << Colors::RED() << "  x The datasets cannot be read: " << e.what() << Colors::RESET() << std::endl;
        return false;
    }
}

static void writeFile(const std::string& name, const values_t& values)
{
    std::ofstream file(name);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot write " + name);
    }
    file << "# Configuration of Platform, written by b_env " << platform_project_version << std::endl;
    for (const auto& question : questions) {
        if (question.key == "csv_json_path" && !isAsked(question.key, values)) {
            file << "# csv_json_path is required when source_data=CsvJSON" << std::endl;
            file << "csv_json_path=" << std::endl;
            continue;
        }
        file << question.key << "=" << values.at(question.key) << std::endl;
    }
}

// Checks an existing file: unknown keys, missing keys, invalid values and the datasets
static int checkOnly(bool loadAll)
{
    auto [values, found] = platform::DotEnv::readFile(".env");
    if (!found) {
        std::cout << Colors::RED() << "There is no .env in " << fs::current_path().string() << "; run b_env to create it" << Colors::RESET() << std::endl;
        return 1;
    }
    std::cout << "Checking .env in " << fs::current_path().string() << std::endl;
    int problems = 0;
    const auto& valid = platform::DotEnv::validValues();
    for (const auto& [key, value] : values) {
        if (valid.find(key) == valid.end()) {
            std::cout << Colors::RED() << "  x " << key << ": unknown key" << Colors::RESET() << std::endl;
            problems++;
        }
    }
    for (const auto& question : questions) {
        auto it = values.find(question.key);
        if (it == values.end()) {
            if (!platform::DotEnv::isOptional(question.key) || isAsked(question.key, values)) {
                std::cout << Colors::RED() << "  x " << question.key << ": missing (" << question.help << ")" << Colors::RESET() << std::endl;
                problems++;
            }
            continue;
        }
        if (!isAsked(question.key, values)) {
            continue;
        }
        auto reason = problem(question.key, it->second, values);
        if (!reason.empty()) {
            std::cout << Colors::RED() << "  x " << question.key << "=" << it->second << ": " << reason << Colors::RESET() << std::endl;
            problems++;
        }
    }
    if (problems) {
        std::cout << problems << " problem(s) in .env; the datasets were not checked" << std::endl;
        return 1;
    }
    std::cout << Colors::GREEN() << "  + " << values.size() << " keys, all valid" << Colors::RESET() << std::endl;
    if (!checkDatasets(values.at("source_data"), loadAll)) {
        return 1;
    }
    std::cout << "The configuration is valid" << std::endl;
    return 0;
}

int main(int argc, char** argv)
{
    if (platform::versionRequested(argc, argv)) {
        return 0;
    }
    argparse::ArgumentParser program("b_env", { platform_project_version.begin(), platform_project_version.end() });
    program.add_description("Creates or checks .env, the configuration that the Platform commands read from the current directory.");
    program.add_argument("--check").help("Check the existing .env and the datasets; write nothing").default_value(false).implicit_value(true);
    program.add_argument("-y", "--yes").help("Ask nothing: keep the current values, or the defaults if there is no .env").default_value(false).implicit_value(true);
    program.add_argument("--set").help("Give a value without being asked, as key=value (can be repeated)").append().default_value(std::vector<std::string>{});
    program.add_argument("--load-all").help("Load every dataset in the check, not only the first one").default_value(false).implicit_value(true);
    program.add_argument("--force").help("Write .env even if the datasets cannot be read").default_value(false).implicit_value(true);
    try {
        program.parse_args(argc, argv);
    }
    catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program;
        return 1;
    }
    bool loadAll = program.get<bool>("load-all");
    if (program.get<bool>("check")) {
        return checkOnly(loadAll);
    }
    bool interactive = !program.get<bool>("yes");
    bool force = program.get<bool>("force");
    //
    // Starting values: the built-in defaults, what the directory shows and the current .env
    //
    values_t values;
    for (const auto& question : questions) {
        values[question.key] = question.fallback;
    }
    values["platform"] = hostName();
    auto [current, found] = platform::DotEnv::readFile(".env");
    if (!found) {
        detectSource(values);
    }
    const auto& valid = platform::DotEnv::validValues();
    for (const auto& [key, value] : current) {
        if (valid.find(key) == valid.end()) {
            std::cout << Colors::RED() << "The key " << key << " of the current .env is unknown and will not be kept" << Colors::RESET() << std::endl;
        } else if (!value.empty()) {
            values[key] = value;
        }
    }
    std::set<std::string> fixed;
    for (const auto& item : program.get<std::vector<std::string>>("set")) {
        auto pos = item.find('=');
        auto key = pos == std::string::npos ? item : item.substr(0, pos);
        if (pos == std::string::npos || valid.find(key) == valid.end()) {
            std::cerr << "--set " << item << ": expected key=value with one of the keys of .env" << std::endl;
            return 1;
        }
        values[key] = item.substr(pos + 1);
        fixed.insert(key);
    }
    //
    // Questions
    //
    if (interactive) {
        std::cout << (found ? "Updating" : "Creating") << " .env in " << fs::current_path().string() << std::endl;
        std::cout << "Press Enter to keep the value in brackets." << std::endl;
    }
    for (const auto& question : questions) {
        const auto& key = question.key;
        if (!isAsked(key, values)) {
            continue;
        }
        bool ask = interactive && !fixed.count(key);
        const std::string before = values[key];
        while (true) {
            if (ask) {
                std::cout << std::endl << Colors::CYAN() << key << Colors::RESET() << ": " << question.help << std::endl;
                auto list = validList(key);
                if (!list.empty()) {
                    std::cout << "  values: " << list << std::endl;
                }
                std::cout << "  [" << values[key] << "]: " << std::flush;
                std::string answer;
                if (!std::getline(std::cin, answer)) {
                    // No more input: the remaining keys keep their values
                    std::cout << std::endl;
                    interactive = false;
                    ask = false;
                } else if (!platform::trim(answer).empty()) {
                    values[key] = platform::trim(answer);
                }
            }
            auto reason = problem(key, values[key], values);
            if (reason.empty()) {
                break;
            }
            std::cout << Colors::RED() << "  " << key << "=" << values[key] << ": " << reason << Colors::RESET() << std::endl;
            if (!ask) {
                return 1;
            }
            // Ask again, offering the value it had
            values[key] = before;
        }
    }
    //
    // Check the datasets with the new configuration before saving it
    //
    const std::string draft = ".env.b_env";
    try {
        writeFile(draft, values);
    }
    catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    std::cout << std::endl << "Checking the datasets (" << values["source_data"] << ")" << std::endl;
    platform::DotEnv::setFile(draft);
    bool ok = checkDatasets(values["source_data"], loadAll);
    platform::DotEnv::setFile(".env");
    if (!ok && !force) {
        bool save = false;
        if (interactive) {
            std::cout << "Save the configuration anyway? [y/N]: " << std::flush;
            std::string answer;
            save = std::getline(std::cin, answer) && !answer.empty() && (answer[0] == 'y' || answer[0] == 'Y');
        }
        if (!save) {
            fs::remove(draft);
            std::cout << ".env was not written" << (interactive ? "" : " (use --force to write it anyway)") << std::endl;
            return 1;
        }
    }
    std::error_code ec;
    if (found) {
        fs::copy_file(".env", ".env.bak", fs::copy_options::overwrite_existing, ec);
    }
    fs::rename(draft, ".env", ec);
    if (ec) {
        std::cerr << "Cannot write .env: " << ec.message() << std::endl;
        return 1;
    }
    std::cout << Colors::GREEN() << ".env written in " << fs::current_path().string() << Colors::RESET()
        << (found ? " (the previous one is in .env.bak)" : "") << std::endl;
    return ok ? 0 : 1;
}
