#include <catch2/catch_test_macros.hpp>
#include <fstream>
#include <sstream>
#include <string>
#include "common/CLocale.h"
#include "common/DotEnv.h"

TEST_CASE("DotEnv checkValue", "[DotEnv]")
{
    using platform::DotEnv;
    SECTION("Enumerated keys")
    {
        REQUIRE(DotEnv::checkValue("source_data", "CsvJSON").empty());
        REQUIRE(DotEnv::checkValue("discretize_algo", "pkilog").empty());
        REQUIRE(DotEnv::checkValue("n_folds", "7") == "must be one of {5, 10}");
        REQUIRE_FALSE(DotEnv::checkValue("score", "f1").empty());
    }
    SECTION("Free text keys")
    {
        REQUIRE(DotEnv::checkValue("platform", "WareWulf").empty());
        REQUIRE(DotEnv::checkValue("platform", "") == "must not be empty");
        // csv_json_path is the only optional key
        REQUIRE(DotEnv::checkValue("csv_json_path", "").empty());
        REQUIRE(DotEnv::isOptional("csv_json_path"));
        REQUIRE_FALSE(DotEnv::isOptional("model"));
    }
    SECTION("Unknown key")
    {
        REQUIRE(DotEnv::checkValue("no_such_key", "1") == "unknown key");
    }
    SECTION("Seeds")
    {
        REQUIRE(DotEnv::checkValue("seeds", "[271]").empty());
        REQUIRE(DotEnv::checkValue("seeds", "[42, 123, 456, 789, 1024]").empty());
        REQUIRE(DotEnv::checkValue("seeds", "[-1]").empty());
        for (const std::string wrong : { "271", "[]", "[a]", "[1,,2]", "[1.5]", "42, 123", "[1, 2", "[-]" }) {
            INFO("seeds=" << wrong);
            REQUIRE_FALSE(DotEnv::checkValue("seeds", wrong).empty());
        }
    }
}

TEST_CASE("DotEnv readFile", "[DotEnv]")
{
    using platform::DotEnv;
    const std::string name = "test_dotenv_readfile.env";
    {
        std::ofstream file(name);
        file << "# a comment" << std::endl << std::endl;
        file << "model = TAN" << std::endl;
        file << "csv_json_path=" << std::endl;
        file << "seeds=[42, 123]" << std::endl;
        file << "not a pair" << std::endl;
        file << "other=a=b" << std::endl;
    }
    auto [values, found] = DotEnv::readFile(name);
    std::remove(name.c_str());
    REQUIRE(found);
    REQUIRE(values.size() == 4);
    REQUIRE(values.at("model") == "TAN");
    REQUIRE(values.at("csv_json_path").empty());
    REQUIRE(values.at("seeds") == "[42, 123]");
    REQUIRE(values.at("other") == "a=b");
    auto [none, foundNone] = DotEnv::readFile("there_is_no_such_file.env");
    REQUIRE_FALSE(foundNone);
    REQUIRE(none.empty());
}

TEST_CASE("Number locale does not depend on the system", "[CLocale]")
{
    std::ostringstream oss;
    oss.imbue(platform::numberLocale());
    oss << 1234567 << " " << std::fixed << 1234.5;
    REQUIRE(oss.str() == "1.234.567 1.234,500000");
}
