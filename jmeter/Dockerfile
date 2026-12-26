# JMeter 5.6.3, non-GUI. Archive is verified against Apache's published SHA-512 (build fails on mismatch).
FROM eclipse-temurin:17-jre-jammy
ARG JMETER_VERSION=5.6.3
ARG JMETER_SHA512=5978a1a35edb5a7d428e270564ff49d2b1b257a65e17a759d259a9283fc17093e522fe46f474a043864aea6910683486340706d745fcdf3db1505fd71e689083
# curl and ca-certificates ship in the base image, so no apt (the driver security group only allows HTTPS out)
RUN curl -fsSL -o /tmp/jm.tgz https://archive.apache.org/dist/jmeter/binaries/apache-jmeter-${JMETER_VERSION}.tgz \
 && echo "${JMETER_SHA512}  /tmp/jm.tgz" | sha512sum -c - \
 && tar -xzf /tmp/jm.tgz -C /opt && ln -s /opt/apache-jmeter-${JMETER_VERSION} /opt/jmeter && rm /tmp/jm.tgz
ENV PATH=/opt/jmeter/bin:$PATH JVM_ARGS="-Xms256m -Xmx1g"
WORKDIR /jmeter
COPY plan /jmeter/plan
COPY data /jmeter/data
COPY run_in_container.sh /jmeter/run_in_container.sh
ENTRYPOINT ["/jmeter/run_in_container.sh"]
